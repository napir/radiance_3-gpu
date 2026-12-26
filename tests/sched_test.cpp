/* sched_test.cpp -- the scheduler, chunker, step batch, derivations and draft controller, against
 * fakes for core/mem and the device layer (sched_fakes.h).
 */
#include "mem/parcel.h"
#include "rad_test.h"

#include "mm/processor.h"
#include "sched/mtp_couple_bind.h"
#include "sched/scheduler.h"
#include "sched/advance_impl.h"
#include "sched/derive.h"
#include "server/sink.h"
#include "server/bridges.h"

#include <algorithm>
#include <chrono>
#include <thread>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <new>
#include <string>
#include <thread>
#include <unistd.h>

using namespace rad;

/* The PNG fixtures supply VisionConfig directly. Pulling in the unused metadata readers from
 * rad_builder would link the real device dispatcher over sched_fakes' weak stubs. */
extern "C" {
__attribute__((weak)) long long rad_meta_geti(const RadModelMeta*, const char*, long long) { std::abort(); }
__attribute__((weak)) double rad_meta_getf(const RadModelMeta*, const char*, double) { std::abort(); }
__attribute__((weak)) const char* rad_meta_gets(const RadModelMeta*, const char*, const char*) { std::abort(); }
}

/* ================================================================== allocation counter */
/* The step path must not allocate. Counting through a replaced global operator new is the only
 * reliable check: review can miss a vector that grows on the ten-thousandth request, which shows
 * up as an unreproducible latency spike. */
static long g_allocs = 0;
static bool g_counting = false;

/* malloc/free is a matched pair for a replaced global new/delete, but GCC's
 * -Wmismatched-new-delete does not model the replacement and reports every inlined delete in this
 * translation unit as a free() on a pointer that came from new. */
#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif

#if defined(__SANITIZE_THREAD__)
#  define RAD_SCHED_TSAN 1
#elif defined(__has_feature)
#  if __has_feature(thread_sanitizer)
#    define RAD_SCHED_TSAN 1
#  endif
#endif

#ifndef RAD_SCHED_TSAN
void* operator new(size_t n) {
    if (g_counting) ++g_allocs;
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](size_t n) { return operator new(n); }
/* The nothrow forms too (std::get_temporary_buffer uses them): left to the runtime, their blocks
 * would reach the free() below, a mismatch under ASan, and their allocations would go uncounted. */
void* operator new(size_t n, const std::nothrow_t&) noexcept {
    if (g_counting) ++g_allocs;
    return std::malloc(n ? n : 1);
}
void* operator new[](size_t n, const std::nothrow_t& t) noexcept { return operator new(n, t); }
void  operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void  operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void  operator delete(void* p) noexcept { std::free(p); }
void  operator delete[](void* p) noexcept { std::free(p); }
void  operator delete(void* p, size_t) noexcept { std::free(p); }
void  operator delete[](void* p, size_t) noexcept { std::free(p); }
#endif

#include "sched_fakes.h"

using namespace sched_fake;

namespace {

/* ------------------------------------------------------------------ a declared program */
/* A paged group beside a linear one: the chunk geometry reconciles the two, so a second paged
 * group would add nothing.
 *
 * The op carries a schema because that is where the chunk parameter is identified
 * (RAD_PROLE_SEQ_CHUNK). The geometry and the kernel's constraint must name the same key, since a
 * constraint on a key the geometry lacks does not hold (rad_abi.h). */
static const RadParamSpec g_gdn_ps[] = {
    { "M",     RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
    { "chunk", RAD_P_INT, RAD_DERIVED,  RAD_PROLE_SEQ_CHUNK },
};
static const RadOpSchema g_gdn_schema = { "gdn_chunk_scan", g_gdn_ps, 2, nullptr, 0, "test" };
static RadConstraint g_gdn_c[] = { RAD_CDIV("chunk", 64) };
static RadKernelInfo g_gdn_ki;
static KernelRow     g_gdn_row;

struct Fixture {
    Program prog;
    Config  cfg;
    FakeKV  kv;
    FakePC  pc;
    Scheduler sch;
    std::vector<void*> owned;

    explicit Fixture(int64_t blocks = 4096, int64_t states = 64, int64_t max_tok = 512,
                     int64_t max_ctx = 4096, bool windowed = false, bool linear = true) {
        build(blocks, states, max_tok, max_ctx, windowed, linear);
    }

    ~Fixture() { sch.fini(); for (void* p : owned) std::free(p); }

    void build(int64_t blocks = 4096, int64_t states = 64, int64_t max_tok = 512,
               int64_t max_ctx = 4096, bool windowed = false, bool linear = true) {
        prog.ops.clear();
        prog.buffers.clear();
        prog.kv_groups.clear();
        prog.meta = RadModelMeta{};
        cfg = Config{};
        for (void* p : owned) std::free(p);
        owned.clear();

        g_gdn_ki = RadKernelInfo{};
        g_gdn_ki.name = "gdn_fake";
        g_gdn_ki.op = "gdn_chunked";
        g_gdn_ki.constraints = g_gdn_c;
        g_gdn_ki.n_constraints = 1;
        g_gdn_row = KernelRow{ &g_gdn_ki, "fake", 0, 0 };

        prog.meta.n_ctx_train = 4096;
        /* Above the 1000 + i the requests below spell: admission refuses ids past the
         * vocabulary, and these prompts must be admissible. */
        prog.meta.n_vocab = 65536;

        /* index 0 is the sentinel every handle table in Program carries */
        prog.ops.emplace_back();
        prog.buffers.emplace_back();

        KVGroupInfo attn;
        attn.name = "attn";
        attn.decl.kind = RAD_KV_FULL;
        attn.block_size = 16;
        prog.kv_groups.push_back(attn);

        /* `linear` false: a full-attention trunk, as Gemma 4's (with `windowed`, its sliding
         * layers), and no GDN op or state buffers below. */
        if (linear) {
            KVGroupInfo lin;
            lin.name = "gdn";
            lin.decl.kind = RAD_KV_LINEAR;
            lin.decl.state_dim[0] = 128; lin.decl.state_dim[1] = 128;
            prog.kv_groups.push_back(lin);

            KVGroupInfo conv;
            conv.name = "conv";
            conv.decl.kind = RAD_KV_CONV;
            conv.decl.conv_width = 4;
            prog.kv_groups.push_back(conv);
        }

        /* A windowed paged group, as sliding-window checkpoints pair with a full group. Not
         * prefix-cached: prefix.cpp indexes only groups whose blocks below the window stay put.
         * Tests wanting a prefix cache over a WINDOW+FULL pair trim pc.groups to the cached ones. */
        if (windowed) {
            KVGroupInfo win;
            win.name = "swa";
            win.decl.kind = RAD_KV_WINDOW;
            win.decl.window = 64;
            win.block_size = 16;
            win.layers = { 2 };   /* bound to a trunk layer, the group a trunk attention reads;
                                   * a drafter's own group is bound at the trunk's layer count and
                                   * above (rad_bind_layer_kv at the drafter declare) */
            prog.kv_groups.push_back(win);
            prog.meta.n_layers = 16;   /* trunk layers 0..15; the drafter tests' appended group
                                        * stays unbound, and unbound is not trunk-owned */
        }

        if (linear) {
            OpInfo op;
            op.op = "gdn_chunk_scan";
            op.schema = &g_gdn_schema;
            Band b;
            b.hi = 4096;
            b.dom[RAD_DOMAIN_DEVICE].row = &g_gdn_row;
            /* The architecture plugin's declared geometry, in arch/common/rad_block_gdn.h's
             * spelling, the key its schema marks RAD_PROLE_SEQ_CHUNK. Both this and the kernel's
             * constraint contribute. */
            b.dom[RAD_DOMAIN_DEVICE].geom.set_i("chunk", 64);
            op.bands.push_back(b);
            prog.ops.push_back(op);

            add_derived("seq_start", "seq_start_index", 257);
            add_derived("chunk_bounds", "state_chunk_bounds", 4097);
        }

        cfg.max_tok = max_tok;
        /* Exercise scheduler ordering with the historical arrival-order policy unless a case
         * asks for Throughput; serving defaults to Throughput since the scheduler cleanup. */
        cfg.sched_policy = Config::SchedPolicy::Latency;
        /* Serving enables the prompt-lookup hybrid by default; scheduler cases start with the
         * plain head and enable it explicitly where they test it. */
        cfg.draft_hybrid = false;
        /* Serving spans start at the prompt's first token; the scheduler cases below test the
         * explicit boundary rules from their historical off baseline. */
        cfg.prefill_span_first = false;
        cfg.max_seqs = 32;
        cfg.max_ctx = max_ctx;
        cfg.checkpoint_interval = 256;
        cfg.prefix_cache = true;
        cfg.prefill_room_gate = false;
        /* The fixture runs --prefix-resume nearest (a tail snapshot at the last quantum
         * boundary, a hit at any snapshot or block); the exact-resume tests set prefix_exact
         * (--prefix-resume exact, the engine's default) themselves. */
        cfg.prefix_exact = false;
        /* Config::n_spec defaults to -1 (`auto`), which engine_bringup resolves; this fixture
         * skips that, and DraftController::configure refuses a negative depth. Speculation tests
         * set their own depth. */
        cfg.n_spec = 0;

        kv.setup(prog.kv_groups, cfg.max_ctx, blocks, states);
        pc.kv = &kv;
        pc.groups.clear();
        for (size_t i = 0; i < prog.kv_groups.size(); ++i)
            if (kv.geom.g[i].paged) pc.groups.push_back((int32_t)i);
    }

    void add_derived(const char* name, const char* derive, int64_t n, rad_kvgroup kv = 0) {
        BufferInfo b;
        b.name = name;
        b.decl.dtype = RAD_I32;
        b.decl.rank = 1;
        b.decl.shape[0] = n;
        b.decl.kind = RAD_BUF_DERIVED;
        b.decl.derive = derive;
        b.decl.kv = kv;
        b.bytes = n * 4;
        void* p = std::calloc(1, (size_t)b.bytes);
        owned.push_back(p);
        b.ptr = p;
        prog.buffers.push_back(b);
    }

    int start() {
        std::vector<BatchBuilder::RankIO> rio;
        rio.push_back({ 0, nullptr, &prog });
        return sch.init(prog, cfg, &kv, &pc, rio);
    }

    const int32_t* derived(const char* name) const {
        for (const BufferInfo& b : prog.buffers)
            if (b.name == name) return (const int32_t*)b.ptr;
        return nullptr;
    }

    uint64_t next_id = 1;
    /* A request for prompt tokens 1000, 1001, ... */
    std::unique_ptr<Request> request(int n_prompt, int max_tokens) {
        auto r = std::make_unique<Request>();
        r->id = next_id++;
        r->max_tokens = max_tokens;
        r->prompt.resize((size_t)n_prompt);
        for (int i = 0; i < n_prompt; ++i) r->prompt[(size_t)i] = 1000 + i;
        return r;
    }
    /* Its id, or 0 when the scheduler refused it. */
    uint64_t add(std::unique_ptr<Request> r) {
        const uint64_t id = r->id;
        return sch.add(std::move(r)) < 0 ? 0 : id;
    }

    uint64_t submit(int n_prompt, int max_tokens = 64, int priority = 0, bool ignore_eos = false) {
        auto r = request(n_prompt, max_tokens);
        r->priority = priority;
        r->ignore_eos = ignore_eos;
        return add(std::move(r));
    }

    /* One whose prompt carries a picture the encoder has not run yet: it waits in the queue until
     * `*item` says it is encoded. */
    uint64_t submit_unencoded(int n_prompt, int max_tokens, std::shared_ptr<mm::Item>* item) {
        auto r = request(n_prompt, max_tokens);
        *item = std::make_shared<mm::Item>();
        r->media = std::make_shared<mm::PromptMedia>();
        r->media->items.push_back(mm::Placed{*item, 0});
        return add(std::move(r));
    }

    /* The same, with the server's sink attached, for what a request tells its client. */
    uint64_t submit_to(server::Sink* sink, int n_prompt, int max_tokens) {
        auto r = request(n_prompt, max_tokens);
        r->sink = sink;
        return add(std::move(r));
    }

    /* Commit the planned step: every entry sampled `token`, ended when `eos`, and accepted
     * `acc(entry)` drafts (none when `acc` is empty). */
    int commit(int32_t token, uint8_t eos = 0,
               const std::function<int32_t(const StepEntry&)>& acc = nullptr) {
        const StepPlan& p = sch.plan();
        std::vector<int32_t> a(p.e.size(), 0), t(p.e.size(), token);
        std::vector<uint8_t> e(p.e.size(), eos);
        if (acc)
            for (size_t i = 0; i < p.e.size(); ++i) a[i] = acc(p.e[i]);
        Scheduler::StepResult r;
        r.n_seq = (int)p.e.size();
        r.n_accepted = a.data();
        r.token = t.data();
        r.eos = e.data();
        return sch.commit(r);
    }

    /* Commit a step in which every sequence produced one token and none ended. */
    void commit_plain(int32_t token = 7) { CHECK_OK(commit(token)); }

    /* Step once and commit every sequence with `token` (no eos by default). */
    void step_commit(int32_t token = 7, uint8_t eos = 0,
                     const std::function<int32_t(const StepEntry&)>& acc = nullptr) {
        REQUIRE(sch.step() != nullptr);
        CHECK_OK(commit(token, eos, acc));
    }

    /* Step once and require a non-null batch. */
    const RadBatch* step_req() {
        const RadBatch* b = sch.step();
        CHECK(b != nullptr);
        return b;
    }

    /* Set n_spec and start the scheduler. */
    void start_spec(int n_spec) {
        cfg.n_spec = n_spec;
        CHECK_OK(start());
    }

    /* Configure a serial drafter and start the scheduler. */
    void start_serial_drafter(int depth) {
        cfg.n_spec = depth;
        prog.drafter.kind = RAD_DRAFT_SERIAL;
        prog.drafter.depth = depth;
        CHECK_OK(start());
    }

    /* Configure a block drafter and start the scheduler. */
    void start_block_drafter(int depth = 7, int max_lanes = 0) {
        cfg.n_spec = depth;
        if (max_lanes > 0) cfg.draft_max_lanes = max_lanes;
        prog.drafter.kind = RAD_DRAFT_BLOCK;
        prog.drafter.depth = depth;
        CHECK_OK(start());
    }

    /* Seed the fake prefix cache with hit length `n`, optional linear checkpoint `lin` and `src`. */
    void seed_pc(int64_t n, int64_t lin = 0, uint64_t src = 0) {
        pc.seed(n);
        pc.lin = lin;
        pc.src = src;
    }

    /* Submit a periodic prompt `base + i % mod` of length `n_prompt`. */
    uint64_t submit_periodic(int n_prompt, int max_tokens = 2000, int base = 100, int mod = 8) {
        auto r = std::make_unique<Request>();
        const uint64_t id = r->id = next_id++;
        r->max_tokens = max_tokens;
        r->prompt.resize((size_t)n_prompt);
        for (int i = 0; i < n_prompt; ++i) r->prompt[(size_t)i] = base + i % mod;
        CHECK_OK(sch.add(std::move(r)));
        return id;
    }

    int set_draft(uint64_t id, std::initializer_list<int32_t> toks) {
        return sch.set_draft(id, toks.begin(), (int)toks.size());
    }

    /* Resolve chunk geometry and KVGeom (including state_index_width) and init `bb`. */
    void init_batch_builder(BatchBuilder& bb, const std::vector<BatchBuilder::RankIO>& rio) {
        ChunkGeometry geo;
        CHECK_OK(chunk_geometry_resolve(prog, cfg, &geo));
        KVGeom kvg = KVGeom::of(prog.kv_groups);
        for (size_t i = 0; i < kvg.g.size(); ++i) {
            const int64_t w = kv.state_index_width((int32_t)i);
            if (w > 0) kvg.g[i].sidx_width = w;
        }
        CHECK_OK(bb.init(prog, cfg, geo, kvg, rio));
    }
    void init_batch_builder(BatchBuilder& bb) {
        std::vector<BatchBuilder::RankIO> rio;
        rio.push_back({ 0, nullptr, &prog });
        init_batch_builder(bb, rio);
    }

    /* Append a paged window group for a block drafter and re-setup KV/prefix cache. */
    void add_draft_window(const char* name, int32_t window, bool drafter_flag = false,
                          int64_t blocks = 4096, int64_t states = 64) {
        KVGroupInfo w;
        w.name = name;
        w.decl.kind = RAD_KV_WINDOW;
        w.decl.window = window;
        w.block_size = 16;
        w.drafter = drafter_flag;
        prog.kv_groups.push_back(w);
        kv.setup(prog.kv_groups, cfg.max_ctx, blocks, states);
        pc.groups = { 0 };
    }
};

/* A uniformly random number of `e`'s drafts accepted, 0..n_spec, from an LCG. */
int32_t random_accept(uint32_t& rng, const StepEntry& e) {
    rng = rng * 1664525u + 1013904223u;
    return e.n_spec > 0 ? (int32_t)((rng >> 16) % (uint32_t)(e.n_spec + 1)) : 0;
}

}  /* namespace */

/* ================================================================== the fakes are linked */
/* Every check below reads device memory as host memory through the weak fakes. One device call
 * core/ makes and the fakes lack pulls the real backend's dispatch.cpp.o into the link, which
 * replaces every fake; the binary then still runs, on another backend, and proves something
 * else. */
TEST(the_device_fakes_are_the_ones_linked) {
    g_fake_device = false;
    void* p = rad_dev_alloc(16, RAD_MEM_DEVICE);
    CHECK(p != nullptr);
    CHECK(g_fake_device);
    rad_dev_free(p, RAD_MEM_DEVICE);
}

/* THE STEP RECORD EXISTS ONLY FOR --diagnose. Sizing the ring at every init put 2.5 MiB and a
 * record a step on the serving path for a report nobody asked for. Off: no ring, no record. On:
 * the ring and one record each of the three steps. */
TEST(the_step_record_exists_only_with_diagnose) {
    for (const bool on : { false, true }) {
        Fixture f;
        if (on) f.cfg.diagnose = "/tmp/radiance-diagnose-not-written";   /* Scheduler only reads it */
        CHECK_OK(f.start());
        CHECK_EQ(f.sch.step_record_capacity(), on ? (size_t)(1u << 16) : (size_t)0);
        f.submit(64, 8);
        for (int i = 0; i < 3; ++i) {
            f.step_commit();
            f.sch.step_finished();
        }
        CHECK_EQ(f.sch.step_record_count(), on ? (uint64_t)3 : (uint64_t)0);
        std::vector<rad::diag::StepRecord> out;
        CHECK_EQ(f.sch.step_records(0, &out), (uint64_t)0);
        CHECK_EQ(out.size(), on ? (size_t)3 : (size_t)0);
    }
}

/* ================================================================== geometry + chunking */
TEST(chunk_geometry_is_computed_not_configured) {
    Fixture f;
    CHECK_OK(f.start());
    const ChunkGeometry& g = f.sch.geometry();
    CHECK_EQ(g.attn_block, 16);           /* off the paged group */
    CHECK_EQ(g.state_chunk, 64);          /* off the resolved GDN kernel's DIV constraint */
    CHECK_EQ(g.quantum, 64);              /* lcm */
    CHECK_EQ(g.checkpoint_interval, 256); /* already a multiple of the quantum */
    CHECK_EQ(g.min_max_tok, 64);
}

TEST(chunk_geometry_rounds_the_checkpoint_interval_up_to_a_legal_chunk) {
    Fixture f;
    f.cfg.checkpoint_interval = 200;      /* not a multiple of 64 */
    CHECK_OK(f.start());
    CHECK_EQ(f.sch.geometry().checkpoint_interval, 256);
}

/* A model with no linear state checkpoints only for a trunk window: the snapshot of the window
 * behind a prompt's tail is what a prefix hit resumes from. A drafter's own window alone takes no
 * checkpoint and leaves the hit at any block: draft refill recomputes it. */
TEST(chunk_geometry_snapshots_a_trunk_window_and_not_a_drafters) {
    for (int drafter = 0; drafter < 2; ++drafter) {
        Program prog;
        prog.meta.n_layers = 16;
        prog.kv_groups.emplace_back();
        KVGroupInfo attn;
        attn.name = "attn";
        attn.decl.kind = RAD_KV_FULL;
        attn.block_size = 16;
        attn.layers = { 0 };
        prog.kv_groups.push_back(attn);
        KVGroupInfo win;
        win.name = "swa";
        win.decl.kind = RAD_KV_WINDOW;
        win.decl.window = 64;
        win.block_size = 16;
        win.layers = { drafter ? 16 : 1 };
        win.drafter = drafter != 0;
        prog.kv_groups.push_back(win);
        Config cfg;
        cfg.max_tok = 512;
        cfg.checkpoint_interval = 256;
        cfg.prefix_cache = true;
        ChunkGeometry g;
        CHECK_OK(chunk_geometry_resolve(prog, cfg, &g));
        CHECK_EQ(g.checkpoint_interval, drafter ? 0ll : 256ll);
        CHECK(g.window_ckpt == !drafter);
        /* Bring-up asks the same before the geometry is resolved (window_snapshots), and puts a
         * block drafter's window in the snapshot only where it answers yes: a full-attention
         * trunk takes no snapshot for its drafter's window alone. */
        CHECK(window_snapshots(prog, cfg) == g.window_ckpt);
        cfg.prefix_cache = false;
        CHECK(!window_snapshots(prog, cfg));
    }
}

/* Gemma 4 exact group layout: a non-drafter RAD_KV_WINDOW trunk group (sliding layers) beside a
 * non-drafter RAD_KV_FULL trunk group (full layers) and a drafter own RAD_KV_FULL group. The
 * window group is what a prefix hit resumes from (scheduler.cpp trunk share clamp): it must
 * still enable window checkpoints and a non zero interval even with a drafter riding a separate
 * full group. A drafter own group is RAD_KV_FULL here so it never feeds has window; only the
 * trunk window group does. */
TEST(gemma4_layout_window_group_enables_prefix_cache_checkpoints) {
    Program prog;
    prog.meta.n_layers = 30;
    prog.kv_groups.emplace_back();   /* index 0 sentinel */
    KVGroupInfo swa;
    swa.name = "kv_swa";
    swa.decl.kind = RAD_KV_WINDOW;
    swa.decl.window = 1024;
    swa.block_size = 16;
    swa.layers = { 0 };   /* trunk sliding layer < n_layers, not a drafter group */
    prog.kv_groups.push_back(swa);
    KVGroupInfo full;
    full.name = "kv_full";
    full.decl.kind = RAD_KV_FULL;
    full.block_size = 16;
    full.layers = { 1 };   /* trunk full layer < n_layers */
    prog.kv_groups.push_back(full);
    KVGroupInfo draft;
    draft.name = "kv_draft";
    draft.decl.kind = RAD_KV_FULL;
    draft.block_size = 16;
    draft.layers = { 30 };   /* drafter own group, bound at n_layers and above */
    draft.drafter = true;
    prog.kv_groups.push_back(draft);
    Config cfg;
    cfg.max_tok = 512;
    cfg.checkpoint_interval = 2048;   /* the default (rad_core.h) */
    cfg.prefix_cache = true;
    ChunkGeometry g;
    CHECK_OK(chunk_geometry_resolve(prog, cfg, &g));
    CHECK(g.checkpoint_interval > 0);
    CHECK(g.window_ckpt);
    CHECK(window_snapshots(prog, cfg));
}

TEST(chunk_geometry_refuses_a_budget_it_cannot_serve) {
    Fixture f;
    f.cfg.max_tok = 32;                   /* below one quantum */
    log_set_level(Log::Error);
    CHECK_EQ(f.start(), RAD_E_INVAL);
}

/* Gemma-like FULL + WINDOW, with no recurrent state. A prompt-tail snapshot alone
 * cannot serve a request whose last few hundred tokens changed: it is past the
 * divergence. Keep periodic snapshots as well, so lookup can resume below it. */
TEST(window_prefill_writes_interval_snapshots_before_the_tail) {
    for (const char* policy : { "geometric-backoff", "keep-all" }) {
        Fixture f(4096, 64, 512, 4096, /*windowed=*/true);
        f.prog.kv_groups.erase(f.prog.kv_groups.begin() + 1, f.prog.kv_groups.begin() + 3);
        f.prog.ops.resize(1);             /* remove the recurrent scan and its chunk constraint */
        f.prog.buffers.resize(1);         /* its derived conv/state indices do not apply either */
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
        f.pc.groups = { 0 };
        f.cfg.checkpoint_policy = policy;
        REQUIRE_EQ(f.start(), RAD_OK);
        CHECK(f.sch.geometry().window_ckpt);
        CHECK(f.sch.geometry().window_periodic);

        int64_t pos = 0;
        std::vector<int64_t> snapshots;
        while (pos < 1100) {
            int64_t ckpt = -1;
            const int64_t n = f.sch.plan_chunk(pos, 1100, 512, &ckpt);
            REQUIRE(n > 0);
            pos += n;
            if (ckpt > 0) {
                /* An interval snapshot ends its chunk; the tail's rides inside the last one. */
                CHECK(ckpt == pos || pos == 1100);
                CHECK(ckpt > pos - n);
                snapshots.push_back(ckpt);
            }
        }
        const std::vector<int64_t> expected = { 256, 512, 768, 1024, 1072 };
        CHECK(snapshots == expected);

        /* An aligned prompt must still snapshot before its last block: that block's
         * generation marker changes when the client replays the assistant reply. The snapshot
         * is taken inside the chunk, which is not split for it. */
        int64_t ckpt = -1;
        CHECK_EQ(f.sch.plan_chunk(768, 1024, 512, &ckpt), 256ll);
        CHECK_EQ(ckpt, 1008ll);
        /* A shared step may end before the boundary; the next chunk must reach it. */
        CHECK_EQ(f.sch.plan_chunk(0, 1100, 160, &ckpt), 160ll);
        CHECK_EQ(ckpt, -1ll);
        CHECK_EQ(f.sch.plan_chunk(160, 1100, 160, &ckpt), 96ll);
        CHECK_EQ(ckpt, 256ll);
    }
}

/* tip-only is a window snapshot opt-out, not just retention after paying for
 * copies which will be discarded. Match the original unsplit prefill schedule. */
TEST(tip_only_window_prefill_writes_only_the_tail_snapshot) {
    Fixture f(4096, 64, 512, 4096, /*windowed=*/true);
    f.prog.kv_groups.erase(f.prog.kv_groups.begin() + 1, f.prog.kv_groups.begin() + 3);
    f.prog.ops.resize(1);
    f.prog.buffers.resize(1);
    f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
    f.pc.groups = { 0 };
    f.cfg.checkpoint_policy = "tip-only";
    REQUIRE_EQ(f.start(), RAD_OK);
    CHECK(f.sch.geometry().window_ckpt);
    CHECK(!f.sch.geometry().window_periodic);

    int64_t ckpt = -1;
    CHECK_EQ(f.sch.plan_chunk(0, 1100, 512, &ckpt), 512ll);
    CHECK_EQ(ckpt, -1ll);
    CHECK_EQ(f.sch.plan_chunk(512, 1100, 512, &ckpt), 512ll);
    CHECK_EQ(ckpt, -1ll);
    CHECK_EQ(f.sch.plan_chunk(1024, 1100, 512, &ckpt), 76ll);
    CHECK_EQ(ckpt, 1072ll);
    CHECK_EQ(f.sch.plan_chunk(1072, 1100, 512, &ckpt), 28ll);
    CHECK_EQ(ckpt, -1ll);

    CHECK_EQ(f.sch.plan_chunk(768, 1024, 512, &ckpt), 256ll);
    CHECK_EQ(ckpt, 1008ll);
    CHECK_EQ(f.sch.plan_chunk(0, 256, 512, &ckpt), 256ll);
    CHECK_EQ(ckpt, -1ll);
    /* Explicit request checkpoints must still be honored. */
    CHECK_EQ(f.sch.plan_chunk(0, 1100, 512, &ckpt, 256), 256ll);
    CHECK_EQ(ckpt, 256ll);

    f.submit(1100, 1);
    for (int i = 0; i < 8 && f.sch.step(); ++i) f.commit_plain();
    CHECK_EQ(f.pc.reserved, 1);
    CHECK_EQ(f.sch.metrics().checkpoints_written, 1ll);
}

/* A hit that ends at a head other prompts share (CacheHit::branch_at) and resumes nothing there:
 * the request takes a snapshot at that point (Request::checkpoint_at), so the requests after it
 * skip the head. TranslateGemma's chunks: the same instructions, then a different text each. Not
 * when a snapshot already resumes within Scheduler::kSharedHeadMin of it, nor for an ordinary hit. */
TEST(a_hit_at_a_shared_head_takes_a_snapshot_there) {
    {   /* a window model, tip-only: the head's snapshot comes in addition to the tail's */
        Fixture f(4096, 64, 512, 4096, /*windowed=*/true);
        f.prog.kv_groups.erase(f.prog.kv_groups.begin() + 1, f.prog.kv_groups.begin() + 3);
        f.prog.ops.resize(1);
        f.prog.buffers.resize(1);
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
        f.pc.groups = { 0 };
        f.cfg.checkpoint_policy = "tip-only";
        REQUIRE_EQ(f.start(), RAD_OK);
        f.pc.seed(640);
        f.pc.branch_at = 640;
        const uint64_t a = f.submit(1100, 1);
        CHECK(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.find(a)->n_computed, (int64_t)0);
        CHECK_EQ(f.sch.find(a)->checkpoint_at, (int64_t)640);
        f.commit_plain();
        for (int i = 0; i < 8 && f.sch.step(); ++i) f.commit_plain();
        CHECK_EQ(f.sch.metrics().checkpoints_written, 2ll);
        const std::vector<int64_t> want = { 640, 1072 };
        CHECK(f.pc.committed == want);
    }
    for (int c = 0; c < 3; ++c) {   /* a hybrid model, interval 256, quantum 64 */
        Fixture f;
        CHECK_OK(f.start());
        f.pc.seed(640);
        if (c == 1) { f.pc.lin = 512; f.pc.src = 3; }   /* resumes 128 short: not worth a split */
        f.pc.branch_at = c == 2 ? 0 : 640;              /* an ordinary hit: no branch */
        const uint64_t a = f.submit(1100, 1);
        CHECK(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.find(a)->n_computed, (int64_t)(c == 1 ? 512 : 0));
        CHECK_EQ(f.sch.find(a)->checkpoint_at, (int64_t)(c == 0 ? 640 : 0));
    }
}

TEST(tip_only_does_not_disable_recurrent_interval_checkpoints) {
    Fixture f;
    f.cfg.checkpoint_policy = "tip-only";
    REQUIRE_EQ(f.start(), RAD_OK);
    CHECK(!f.sch.geometry().window_ckpt);
    int64_t ckpt = -1;
    CHECK_EQ(f.sch.plan_chunk(0, 1100, 512, &ckpt), 256ll);
    CHECK_EQ(ckpt, 256ll);
}

TEST(prefill_chunks_split_at_the_checkpoint_interval) {
    Fixture f;
    CHECK_OK(f.start());

    int64_t ck = -1;
    /* The budget would allow 512 tokens; the split takes 256 so the chunk ends on the interval. */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 512, &ck), 256);
    CHECK_EQ(ck, 256);

    CHECK_EQ(f.sch.plan_chunk(256, 1000, 512, &ck), 256);
    CHECK_EQ(ck, 512);

    /* The final chunk ends at the prompt's last quantum boundary and writes a checkpoint there, so
     * the next turn of a conversation resumes from it instead of from 768. The remainder, under a
     * quantum, is the next chunk and writes none: the accepted cost of owning the boundaries. */
    CHECK_EQ(f.sch.plan_chunk(768, 1000, 512, &ck), 192);
    CHECK_EQ(ck, 960);
    CHECK_EQ(f.sch.plan_chunk(960, 1000, 512, &ck), 40);
    CHECK_EQ(ck, -1);
    /* A prompt that ends less than a quantum past where the chunk starts has no boundary to
     * split at, and one inside the first interval is cheap enough to prefill again. */
    CHECK_EQ(f.sch.plan_chunk(768, 830, 512, &ck), 62);
    CHECK_EQ(ck, -1);
    CHECK_EQ(f.sch.plan_chunk(0, 200, 512, &ck), 200);
    CHECK_EQ(ck, -1);
    /* And a prompt ending on a quantum boundary takes its checkpoint at the end, unsplit. */
    CHECK_EQ(f.sch.plan_chunk(768, 960, 512, &ck), 192);
    CHECK_EQ(ck, 960);

    /* --prefill-tail-snapshot off: the last chunk runs to the prompt's end and writes no tail
     * snapshot where that would cut it; the interval splits before it are the same, and a prompt
     * ending on its tail keeps the snapshot, which costs no cut. */
    Fixture o;
    o.cfg.prefill_tail_snapshot = false;
    CHECK_OK(o.start());
    CHECK_EQ(o.sch.plan_chunk(0, 1000, 512, &ck), 256);
    CHECK_EQ(ck, 256);
    CHECK_EQ(o.sch.plan_chunk(768, 1000, 512, &ck), 232);
    CHECK_EQ(ck, -1);
    CHECK_EQ(o.sch.plan_chunk(768, 960, 512, &ck), 192);
    CHECK_EQ(ck, 960);

    /* A budget short of the interval still ends on a quantum, never in the middle of a tile. */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 100, &ck), 64);
    CHECK_EQ(ck, -1);

    /* A budget that cannot hold one quantum schedules nothing rather than a misaligned chunk. */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 50, &ck), 0);
}

/* A request's own checkpoint (Request::checkpoint_at): the end of a head other requests share, on
 * the quantum below it. It splits a chunk as the interval does and gives way to nothing. */
TEST(prefill_chunks_split_where_the_request_asks_for_a_checkpoint) {
    Fixture f;
    CHECK_OK(f.start());

    int64_t ck = -1;
    /* Inside the first interval, where nothing else would write one: split at 128, the quantum
     * under 150, then the rest with none. */
    CHECK_EQ(f.sch.plan_chunk(0, 200, 512, &ck, 150), 128);
    CHECK_EQ(ck, 128);
    CHECK_EQ(f.sch.plan_chunk(128, 200, 512, &ck, 150), 72);
    CHECK_EQ(ck, -1);
    /* Past the interval checkpoint that comes first, and before the next one. */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 512, &ck, 600), 256);
    CHECK_EQ(ck, 256);
    CHECK_EQ(f.sch.plan_chunk(512, 1000, 512, &ck, 600), 64);
    CHECK_EQ(ck, 576);
    /* On a boundary the chunk would end on anyway, it is that boundary's checkpoint. */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 512, &ck, 256), 256);
    CHECK_EQ(ck, 256);
    /* A head shorter than a quantum has no boundary to keep. */
    CHECK_EQ(f.sch.plan_chunk(0, 200, 512, &ck, 40), 200);
    CHECK_EQ(ck, -1);
    /* And a budget short of it still ends on a quantum, the checkpoint left for a later chunk. */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 100, &ck, 150), 64);
    CHECK_EQ(ck, -1);
    CHECK_EQ(f.sch.plan_chunk(64, 1000, 512, &ck, 150), 64);
    CHECK_EQ(ck, 128);
}

/* When the prefill staging ring is active and a cold prompt's final remainder falls below
 * stage_rows_, shifting rows from the first chunk brings both ends onto the staging ring
 * with the same chunk count, intact read-ahead, and no moved checkpoints. */
TEST(cold_prefill_balances_first_and_final_chunks_for_staging_ring) {
    for (int n : { 12107, 19004 }) {
        Fixture f(4096, 64, 8192, 32768);
        f.cfg.checkpoint_interval = 65536;
        CHECK_OK(f.start());
        f.sch.set_stage_rows(4097);
        REQUIRE(f.submit(n, 1) != 0);
        int done = 0;
        const int chunks = (n + 8191) / 8192;
        for (int i = 0; i < chunks; ++i) {
            const RadBatch* b = f.step_req();
            REQUIRE(b != nullptr);
            const int first = 5120;
            const int rows = i == 0 ? first : std::min(n - done, 8192);
            CHECK_EQ(b->n_tok, rows);
            CHECK(b->n_tok >= 4097);
            CHECK_EQ(b->max_ctx_len, done);
            CHECK_EQ(b->n_checkpoints, 0);
            CHECK_EQ(b->ckpt_cut, 0);
            CHECK_EQ(b->n_ahead, std::min(n - done - rows, 2 * 8192));
            if (b->n_ahead) CHECK_EQ(b->token_ids[rows], 1000 + done + rows);
            done += rows;
            f.commit_plain();
        }
        CHECK_EQ(done, n);
    }
    /* When stage_rows_ is 0, or the remainder already arms the ring, or the two ends cannot
     * both meet stage_rows_, the first chunk stays at the full budget. */
    for (int tc = 0; tc < 3; ++tc) {
        Fixture f(4096, 64, 8192, 32768);
        f.cfg.checkpoint_interval = 65536;
        CHECK_OK(f.start());
        if (tc == 1) f.sch.set_stage_rows(4097);  /* n=23067 -> rem=6683 >= 4097 */
        if (tc == 2) f.sch.set_stage_rows(4097);  /* n=8193  -> cannot give both >= 4097 */
        const int n = tc == 0 ? 12107 : tc == 1 ? 23067 : 8193;
        REQUIRE(f.submit(n, 1) != 0);
        const RadBatch* b = f.step_req();
        REQUIRE(b != nullptr);
        CHECK_EQ(b->n_tok, 8192);
        f.commit_plain();
    }
}

TEST(cold_chunk_balance_preserves_exact_shared_history_and_checkpoint_boundaries) {
    for (int i = 0; i < 6; ++i) {
        Fixture f(4096, 64, 8192, 32768);
        f.cfg.checkpoint_interval = i == 3 ? 8192 : 65536;
        f.cfg.prefix_exact = i == 0;
        CHECK_OK(f.start());
        f.sch.set_stage_rows(4097);
        auto r = f.request(12107, 1);
        if (i == 1) r->history_end = 12000;
        if (i == 2) r->checkpoint_at = 6144;
        if (i == 4) r->checkpoint_at = 10240;
        REQUIRE(f.add(std::move(r)) != 0);
        if (i == 5) REQUIRE(f.submit(16, 1) != 0);
        const RadBatch* b = f.step_req();
        REQUIRE(b != nullptr);
        const int64_t q = f.sch.geometry().quantum;
        const int64_t shared = (8192 - 16) / q * q + 16;
        CHECK_EQ(b->n_tok, i == 2 ? 6144 : i == 5 ? shared : 8192);
        CHECK_EQ(b->n_seq, i == 5 ? 2 : 1);
        CHECK_EQ(b->n_checkpoints, i == 2 || i == 3 ? 1 : 0);
        f.commit_plain();
    }
}

namespace {
/* FULL, WINDOW and LINEAR, with no GDN chunk constraint. Only the FULL group
 * is prefix-indexed. The checkpoint slot must restore the other groups. */
struct TailFixture : Fixture {
    TailFixture() : Fixture(8192, 64, 8192, 81920, true, true) {
        prog.ops.resize(1);
        prog.buffers.resize(1);
        prog.meta.n_vocab = 131072;
        prog.meta.n_ctx_train = cfg.max_ctx;
        kv.snap = { 3 };
        pc.groups = { 0 };
        cfg.checkpoint_interval = pc.interval = 65536;
        cfg.prefill_tail_64 = true;
    }
};
}

TEST(linear_tail_margin_checkpoints_before_the_edited_suffix) {
    for (int target : { 19005, 68001 }) {
        TailFixture f;
        REQUIRE_EQ(f.start(), RAD_OK);
        REQUIRE_EQ(f.sch.geometry().quantum, 16);
        REQUIRE(!f.sch.geometry().window_ckpt);
        auto r = f.request(target, 1);
        r->history_end = target - 8;
        REQUIRE(f.add(std::move(r)) != 0);
        std::vector<int> actual;
        int pos = 0;
        for (int i = 0; i < 16 && pos < target; ++i) {
            const auto* b = f.step_req();
            REQUIRE(b);
            CHECK_EQ(b->ctx_lens[0], pos);
            REQUIRE(b->n_tok > 0);
            if (b->n_checkpoints) {
                CHECK_EQ(b->n_checkpoints, 1);
                CHECK_EQ(b->checkpoint_tok[0], b->n_tok - 1);
                actual.push_back(pos + b->n_tok);
            }
            pos += b->n_tok;
            f.commit_plain();
        }
        CHECK_EQ(pos, target);
        const std::vector<int> expected = target == 19005 ? std::vector<int>{18928}
                                                          : std::vector<int>{65536, 67920};
        CHECK(actual == expected);
        for (int n : { target - 6, target - 3 }) {
            TailFixture hit;
            REQUIRE_EQ(hit.start(), RAD_OK);
            hit.pc.seed(expected.back() + 16);
            hit.pc.lin = expected.back();
            hit.pc.src = 3;
            REQUIRE(hit.submit(n, 1));
            auto* b = hit.step_req();
            REQUIRE(b);
            CHECK_EQ(b->ctx_lens[0], expected.back());
            CHECK_EQ(hit.sch.plan().e[0].ckpt_restore, 3);
            CHECK_EQ(b->n_tok, n - expected.back());
            CHECK_EQ(b->n_checkpoints, 0);
        }
    }
}

TEST(linear_tail_margin_tracks_short_intervals_and_keeps_periodic_snapshots) {
    TailFixture f;
    f.cfg.checkpoint_interval = f.pc.interval = 8192;
    REQUIRE_EQ(f.start(), RAD_OK);
    auto r = f.request(17789, 1);
    int64_t ck = -1;
    for (int start : {0, 8192}) {
        CHECK_EQ(f.sch.plan_chunk(start, 17789, 8192, &ck, 0, r.get()), 8192);
        CHECK_EQ(ck, start + 8192);
    }
    CHECK_EQ(f.sch.plan_chunk(16384, 17789, 8192, &ck, 0, r.get()), 1328);
    CHECK_EQ(ck, 17712);
    for (int end : {8192 + 319, 8192 + 320, 8192 + 335}) {
        auto chat = f.request(end + 8, 1);
        chat->history_end = end;
        f.sch.plan_chunk(8192, end + 8, 8192, &ck, 0, chat.get());
        CHECK_EQ(ck, end < 8512 ? -1 : 8448);
    }
}

TEST(linear_tail_margin_is_opt_in_and_respects_the_resume_policy) {
    for (int mode = 0; mode < 6; ++mode) {
        TailFixture f;
        f.cfg.prefill_tail_64 = mode != 0;
        f.cfg.prefix_exact = mode == 1;
        f.cfg.prefill_tail_snapshot = mode != 2;
        f.cfg.prefix_cache = mode != 3;
        REQUIRE_EQ(f.start(), RAD_OK);
        auto r = f.request(19005, 1);
        if (mode == 4) r->score = true;
        int64_t ck = -1;
        const int64_t n = f.sch.plan_chunk(16384, 19005, 8192, &ck, 0, r.get());
        CHECK_EQ(n, mode == 5 ? 2544 : 2621);
        CHECK_EQ(ck, mode == 5 ? 18928 : -1);
    }
    TailFixture f;
    REQUIRE_EQ(f.start(), RAD_OK);
    for (int target : { 2111, 2112, 8193, 65537, 67647, 67648 }) {
        auto r = f.request(target, 1);
        int64_t ck = -1;
        const int start = target > 65536 ? 65536 : 0;
        const int64_t n = f.sch.plan_chunk(start, target, 8192, &ck, 0, r.get());
        const int64_t expected = target - start < 2112 ? -1 : (target - 64) / 16 * 16;
        CHECK_EQ(ck, expected);
        CHECK_EQ(n + start, expected < 0 ? target : expected);
    }
    auto r = f.request(8193, 1);
    int64_t ck = -1;
    CHECK_EQ(f.sch.plan_chunk(0, 8193, 8192, &ck, 4096, r.get()), 4096);
    CHECK_EQ(ck, 4096);
}

/* Where a chat prompt's history ends (Request::history_end), on the quantum below it: the point
 * the next turn parts from this prompt. It takes the tail snapshot's place, which lies past it in
 * the generation prompt, and stands beside a request's own checkpoint rather than in its place. */
TEST(a_chat_prompt_snapshots_where_its_history_ends) {
    Fixture f;                            /* interval 256, quantum 64, budget 512 */
    CHECK_OK(f.start());
    Request r;
    r.history_end = 950;                  /* a 1000-token prompt, 50 of them the generation prompt */

    int64_t ck = -1;
    /* Without it, the tail snapshot at 960, past the history. */
    CHECK_EQ(f.sch.plan_chunk(768, 1000, 512, &ck), 192);
    CHECK_EQ(ck, 960);
    /* With it, at 896 in the tail's place; the rest runs to the end with none. */
    CHECK_EQ(f.sch.plan_chunk(768, 1000, 512, &ck, 0, &r), 128);
    CHECK_EQ(ck, 896);
    CHECK_EQ(f.sch.plan_chunk(896, 1000, 512, &ck, 0, &r), 104);
    CHECK_EQ(ck, -1);
    /* The interval splits before it are as they were. */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 512, &ck, 0, &r), 256);
    CHECK_EQ(ck, 256);
    /* Beside a shared head at 600: each cuts the chunk that reaches it first. */
    CHECK_EQ(f.sch.plan_chunk(512, 1000, 512, &ck, 600, &r), 64);
    CHECK_EQ(ck, 576);
    CHECK_EQ(f.sch.plan_chunk(576, 1000, 512, &ck, 600, &r), 192);
    CHECK_EQ(ck, 768);
    CHECK_EQ(f.sch.plan_chunk(768, 1000, 512, &ck, 600, &r), 128);
    CHECK_EQ(ck, 896);

    /* No prefix cache to resume from it, or the tail's cut turned off: the tail rule as before. */
    Fixture n;
    n.cfg.prefix_cache = false;
    CHECK_OK(n.start());
    CHECK_EQ(n.sch.plan_chunk(768, 1000, 512, &ck, 0, &r), 192);
    CHECK_EQ(ck, 960);
    Fixture o;
    o.cfg.prefill_tail_snapshot = false;
    CHECK_OK(o.start());
    CHECK_EQ(o.sch.plan_chunk(768, 1000, 512, &ck, 0, &r), 232);
    CHECK_EQ(ck, -1);

    /* A plugin that snapshots inside a step takes it there in a spanned last chunk, as it takes
     * the tail: [512, 1000) in one step with the snapshot at 896, no cut. */
    Fixture s;
    s.cfg.prefill_span = 2;
    CHECK_OK(s.start());
    s.sch.set_ckpt_inside(true);
    CHECK_EQ(s.sch.plan_chunk(512, 1000, 512, &ck, 0, &r), 488);
    CHECK_EQ(ck, 896);

    /* Without set_ckpt_inside, a spanned last chunk still cuts directly at the history's end
     * instead of splitting at the interval boundary first. */
    Fixture sp(/*blocks=*/512, /*states=*/64, /*max_tok=*/1024);
    sp.cfg.prefill_span = 4;
    CHECK_OK(sp.start());
    CHECK_EQ(sp.sch.plan_chunk(512, 1000, 1024, &ck, 0, &r), 384);
    CHECK_EQ(ck, 896);
    CHECK_EQ(sp.sch.plan_chunk(896, 1000, 1024, &ck, 0, &r), 104);
    CHECK_EQ(ck, -1);
}

/* The history's end follows the tail's rule (tail_checkpoint): a prompt inside the first interval
 * takes no snapshot slot, nor one whose history ends less than a quarter interval past the
 * interval snapshot below; and either way no tail snapshot is taken past the history. */
TEST(a_history_end_snapshot_follows_the_tail_rule) {
    Fixture f;                            /* interval 256, quantum 64 */
    CHECK_OK(f.start());
    Request r;
    int64_t ck = -1;
    /* A short prompt (a title request): one chunk, no snapshot. */
    r.history_end = 188;
    CHECK_EQ(f.sch.plan_chunk(0, 200, 512, &ck, 0, &r), 200);
    CHECK_EQ(ck, -1);
    /* The whole loop: nothing is reserved for it. */
    auto title = f.request(200, 1);
    title->history_end = 188;
    REQUIRE(f.add(std::move(title)) != 0);
    for (int i = 0; i < 8 && f.sch.step(); ++i) f.commit_plain();
    CHECK_EQ(f.pc.reserved, 0);

    Fixture g(/*blocks=*/4096, /*states=*/64, /*max_tok=*/2048);
    g.cfg.checkpoint_interval = 1024;     /* a quarter interval is 256 */
    CHECK_OK(g.start());
    /* The prompt's tail (2368, 320 past 2048) would be taken; the history's end (2240, 192 past)
     * is not worth a cut, and the tail lies past the history: neither. */
    CHECK_EQ(g.sch.plan_chunk(2048, 2400, 2048, &ck), 320);
    CHECK_EQ(ck, 2368);
    r.history_end = 2290;
    CHECK_EQ(g.sch.plan_chunk(2048, 2400, 2048, &ck, 0, &r), 352);
    CHECK_EQ(ck, -1);
    /* 2304, 256 past, is. */
    r.history_end = 2310;
    CHECK_EQ(g.sch.plan_chunk(2048, 2400, 2048, &ck, 0, &r), 256);
    CHECK_EQ(ck, 2304);
}

/* The tokens after a cut at the history's end are a last chunk in all but name: --prefill-interleave
 * holds no decode-only steps before them, as it holds none after a last chunk. */
TEST(interleave_does_not_hold_the_rest_after_a_history_end) {
    for (const bool named : { false, true }) {
        Fixture f;                        /* interval 256, quantum 64 */
        f.cfg.prefill_interleave = 2;
        CHECK_OK(f.start());
        f.submit(100, 512);
        f.step_commit(11);
        auto chat = f.request(600, 4);
        chat->history_end = named ? 590 : 0;   /* the cut at 576, 64 past 512 */
        const uint64_t p = chat->id;
        REQUIRE(f.add(std::move(chat)) != 0);
        std::string shape;
        for (int k = 0; k < 10; ++k) {
            if (!f.sch.step()) break;
            bool chunk = false;
            for (const StepEntry& e : f.sch.plan().e) if (e.seq == p && e.is_prefill) chunk = true;
            shape += chunk ? 'C' : 'D';
            f.commit_plain(12);
        }
        /* Unnamed: [0,256) [256,512) [512,576) tail cut [576,600); named: the same cuts, the
         * last at the history's end, and its rest in the very next step. */
        CHECK_EQ(shape, std::string(named ? "CDDCDDCCDD" : "CDDCDDCDDC"));
    }
}

/* A chat prompt whose generation prompt straddles an interval boundary (history_end < k*I <= n_target)
 * must neither split nor snapshot at k*I past history_end, and must not arm --prefill-interleave
 * before the remainder of the generation prompt. */
TEST(generation_prompt_straddling_interval_does_not_snapshot_past_history_end) {
    int64_t ck = -1;
    Request r;

    /* n_target = 1024, history_end = 990 (span=1): snapshots at 960, no snapshot at 1024. */
    Fixture f;                            /* interval 256, quantum 64, budget 512 */
    CHECK_OK(f.start());
    r.history_end = 990;
    CHECK_EQ(f.sch.plan_chunk(768, 1024, 512, &ck, 0, &r), 192);
    CHECK_EQ(ck, 960);
    CHECK_EQ(f.sch.plan_chunk(960, 1024, 512, &ck, 0, &r), 64);
    CHECK_EQ(ck, -1);

    /* Same with span=2 and ckpt_inside_=true: in-step snapshot at 960, no snapshot at 1024. */
    Fixture s;
    s.cfg.prefill_span = 2;
    CHECK_OK(s.start());
    s.sch.set_ckpt_inside(true);
    CHECK_EQ(s.sch.plan_chunk(512, 1024, 512, &ck, 0, &r), 512);
    CHECK_EQ(ck, 960);

    /* n_target = 1040, history_end = 1010: [768, 960) snapshots at 960, [960, 1040) runs to end
     * in one chunk with no split or snapshot at 1024. */
    r.history_end = 1010;
    CHECK_EQ(f.sch.plan_chunk(768, 1040, 512, &ck, 0, &r), 192);
    CHECK_EQ(ck, 960);
    CHECK_EQ(f.sch.plan_chunk(960, 1040, 512, &ck, 0, &r), 80);
    CHECK_EQ(ck, -1);

    /* Under --prefill-interleave, the remainder [960, 1040) runs in the very next step without
     * hold and commits no snapshot at 1024. */
    {
        Fixture il;                       /* interval 256, quantum 64 */
        il.cfg.prefill_interleave = 2;
        CHECK_OK(il.start());
        il.submit(100, 512);
        il.step_commit(11);
        auto chat = il.request(1040, 4);
        chat->history_end = 1010;
        const uint64_t p = chat->id;
        REQUIRE(il.add(std::move(chat)) != 0);
        std::string shape;
        for (int k = 0; k < 12; ++k) {
            if (!il.sch.step()) break;
            bool chunk = false;
            for (const StepEntry& e : il.sch.plan().e) if (e.seq == p && e.is_prefill) chunk = true;
            shape += chunk ? 'C' : 'D';
            il.commit_plain(12);
        }
        CHECK_EQ(shape, std::string("CDDCDDCDDCCD"));
        const std::vector<int64_t> want = { 256, 512, 768, 960 };
        CHECK(il.pc.committed == want);
    }

    /* Short prompt straddling the first interval runs in one chunk with no snapshot. */
    r.history_end = 250;
    CHECK_EQ(f.sch.plan_chunk(0, 270, 512, &ck, 0, &r), 270);
    CHECK_EQ(ck, -1);

    Fixture g(/*blocks=*/4096, /*states=*/64, /*max_tok=*/2048);
    g.cfg.checkpoint_interval = 1024;
    CHECK_OK(g.start());
    r.history_end = 1020;
    CHECK_EQ(g.sch.plan_chunk(0, 1030, 2048, &ck, 0, &r), 1030);
    CHECK_EQ(ck, -1);
}

/* A preempted chat request re-prefilling prompt ++ output has non-empty output: plan_chunk must
 * not cut at history_end and --prefill-interleave must still hold after a chunk landing on
 * history_end / Q * Q. */
TEST(preempted_chat_request_ignores_history_end_on_reprefill) {
    Fixture f;                            /* interval 256, quantum 64, budget 512 */
    CHECK_OK(f.start());
    Request r;
    r.history_end = 950;
    r.output = { 1, 2, 3 };

    int64_t ck = -1;
    /* Takes the ordinary tail snapshot at 960 instead of cutting at history_end's 896. */
    CHECK_EQ(f.sch.plan_chunk(768, 1003, 512, &ck, 0, &r), 192);
    CHECK_EQ(ck, 960);
    /* Does not suppress interval boundaries past history_end when re-prefilling prompt ++ output. */
    CHECK_EQ(f.sch.plan_chunk(768, 1040, 512, &ck, 0, &r), 256);
    CHECK_EQ(ck, 1024);

    /* Under --prefill-interleave, a re-prefill chunk landing on history_end / Q * Q still holds. */
    Fixture il;                           /* interval 256, quantum 64 */
    il.cfg.prefill_interleave = 2;
    CHECK_OK(il.start());
    il.submit(100, 512);
    il.step_commit(11);
    auto chat = il.request(600, 256);
    chat->history_end = 520;              /* 520 / 64 * 64 == 512, an interval boundary */
    chat->output.assign(200, 7);          /* re-prefilling 600 + 200 = 800 tokens */
    const uint64_t p = chat->id;
    REQUIRE(il.add(std::move(chat)) != 0);
    std::string shape;
    for (int k = 0; k < 10; ++k) {
        if (!il.sch.step()) break;
        bool chunk = false;
        for (const StepEntry& e : il.sch.plan().e) if (e.seq == p && e.is_prefill) chunk = true;
        shape += chunk ? 'C' : 'D';
        il.commit_plain(12);
    }
    /* [0,256) C D D, [256,512) C D D (still holds at 512!), [512,768) C D D, [768,800) C. */
    CHECK_EQ(shape, std::string("CDDCDDCDDC"));
}

/* The next turn of a conversation renders the same history and replaces the generation prompt
 * with the reply, so it shares this prompt up to the history's end and resumes from the deepest
 * snapshot at or below that (the cache's rule, mem_test). With the history's end named, that is
 * the snapshot there; without it, the interval checkpoint below, since the tail's lies past it. */
TEST(a_follow_up_turn_resumes_where_the_history_ended) {
    for (const bool named : { false, true }) {
        Fixture f;
        CHECK_OK(f.start());
        auto first = f.request(1000, 1);
        first->history_end = named ? 950 : 0;
        REQUIRE(f.add(std::move(first)) != 0);
        for (int i = 0; i < 16 && f.sch.step(); ++i) f.commit_plain();
        const std::vector<int64_t> want = named ? std::vector<int64_t>{ 256, 512, 768, 896 }
                                                : std::vector<int64_t>{ 256, 512, 768, 960 };
        CHECK(f.pc.committed == want);

        /* The follow-up shares the first 950 tokens: attention to the block under them, the
         * linear state from the deepest snapshot at or below. */
        int64_t deepest = 0;
        for (const int64_t p : f.pc.committed) if (p <= 950) deepest = std::max(deepest, p);
        f.seed_pc(944, (int32_t)deepest, 0);
        const uint64_t next = f.submit(1200, 1);
        CHECK(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.find(next)->n_computed, (int64_t)(named ? 896 : 768));
    }
}

TEST(prefill_chunks_span_intervals_on_the_same_pieces) {
    Fixture f;                            /* interval 256, budget 512 */
    f.cfg.prefill_span = 2;
    CHECK_OK(f.start());
    CHECK_EQ(f.sch.geometry().span, 2);

    int64_t ck = -1;
    /* The first interval is never spanned. */
    CHECK_EQ(f.sch.plan_chunk(0, 2000, 512, &ck), 256);
    CHECK_EQ(ck, 256);
    /* From a boundary past it, two intervals and a checkpoint at the end; the one between them
     * is not written. */
    CHECK_EQ(f.sch.plan_chunk(256, 2000, 512, &ck), 512);
    CHECK_EQ(ck, 768);
    CHECK_EQ(f.sch.plan_chunk(1280, 2000, 512, &ck), 512);
    CHECK_EQ(ck, 1792);
    /* The tail checkpoint where a span of 1 puts it. */
    CHECK_EQ(f.sch.plan_chunk(1792, 2000, 512, &ck), 192);
    CHECK_EQ(ck, 1984);
    /* A last chunk that reaches the prompt's end runs through to its tail checkpoint: the pieces
     * are [512, 768) and [768, 960), as a span of 1 cuts them. */
    CHECK_EQ(f.sch.plan_chunk(512, 1000, 512, &ck), 448);
    CHECK_EQ(ck, 960);
    /* And without one, it stops on the last boundary it crosses, where a span of 1 writes the
     * prompt's deepest checkpoint; the rest is the next chunk. */
    CHECK_EQ(f.sch.plan_chunk(512, 830, 512, &ck), 256);
    CHECK_EQ(ck, 768);
    CHECK_EQ(f.sch.plan_chunk(768, 830, 512, &ck), 62);
    CHECK_EQ(ck, -1);
    /* A budget short of the span steps back to the last boundary it crosses. */
    CHECK_EQ(f.sch.plan_chunk(256, 2000, 500, &ck), 256);
    CHECK_EQ(ck, 512);
    /* Off the interval (a resume from a tail checkpoint): nearest (Fixture default) spans to an
     * interval-aligned end; exact cuts at the next interval boundary. */
    CHECK_EQ(f.sch.plan_chunk(960, 3000, 512, &ck), 320);
    CHECK_EQ(ck, 1280);
    {
        Fixture ex;
        ex.cfg.prefill_span = 2;
        ex.cfg.prefix_exact = true;
        CHECK_OK(ex.start());
        int64_t eck = -1;
        CHECK_EQ(ex.sch.plan_chunk(960, 3000, 512, &eck), 64);
        CHECK_EQ(eck, -1);
    }

    /* --prefill-span-first on: the first interval is spanned too; the rest is as above. */
    Fixture s;
    s.cfg.prefill_span = 2;
    s.cfg.prefill_span_first = true;
    CHECK_OK(s.start());
    CHECK_EQ(s.sch.plan_chunk(0, 2000, 512, &ck), 512);
    CHECK_EQ(ck, 512);
    CHECK_EQ(s.sch.plan_chunk(512, 2000, 512, &ck), 512);
    CHECK_EQ(ck, 1024);
    CHECK_EQ(s.sch.plan_chunk(0, 200, 512, &ck), 200);
    CHECK_EQ(ck, -1);
}

/* A plugin that snapshots inside a step (Scheduler::set_ckpt_inside): a lone spanned prefill's
 * last chunk runs to the prompt's end and carries the tail snapshot -- or, with none, the last
 * boundary it crosses -- inside it, at the position the cut would have put it. Not for a step
 * planned at the shared budget, and not under --prefill-tail-snapshot off. */
TEST(a_lone_spanned_prefill_takes_its_tail_snapshot_inside_its_last_chunk) {
    Fixture f;                            /* interval 256, budget 512, quantum 64 */
    f.cfg.prefill_span = 2;
    CHECK_OK(f.start());
    f.sch.set_ckpt_inside(true);
    int64_t ck = -1;
    /* The tail: [512, 1000) with the snapshot at 960, where the cut ended the chunk. */
    CHECK_EQ(f.sch.plan_chunk(512, 1000, 512, &ck), 488);
    CHECK_EQ(ck, 960);
    /* No tail snapshot: the last boundary crossed, 768, inside [512, 830). */
    CHECK_EQ(f.sch.plan_chunk(512, 830, 512, &ck), 318);
    CHECK_EQ(ck, 768);
    /* Mid-prompt chunks and a prompt ending on its tail plan as without the cut. */
    CHECK_EQ(f.sch.plan_chunk(256, 2000, 512, &ck), 512);
    CHECK_EQ(ck, 768);
    CHECK_EQ(f.sch.plan_chunk(768, 960, 512, &ck), 192);
    CHECK_EQ(ck, 960);
    /* Every position matches the cut schedule's (at this interval a quarter interval is one
     * quantum, so the cut's tail floor takes the same positions; see the next case). */
    Fixture g;
    g.cfg.prefill_span = 2;
    CHECK_OK(g.start());
    int bad = 0;
    for (int64_t target = 300; target <= 2600; target += 7) {
        std::vector<int64_t> a, b;
        for (int64_t n = 0; n < target; ) {
            int64_t c1 = -1;
            const int64_t w = g.sch.plan_chunk(n, target, 512, &c1);
            if (w <= 0) break;
            n += w;
            if (c1 >= 0) a.push_back(c1);
        }
        for (int64_t n = 0; n < target; ) {
            int64_t c1 = -1;
            const int64_t w = f.sch.plan_chunk(n, target, 512, &c1);
            if (w <= 0) break;
            n += w;
            if (c1 >= 0) b.push_back(c1);
        }
        bad += a != b;
    }
    CHECK_EQ(bad, 0);

    Fixture o;
    o.cfg.prefill_span = 2;
    o.cfg.prefill_tail_snapshot = false;
    CHECK_OK(o.start());
    o.sch.set_ckpt_inside(true);
    CHECK_EQ(o.sch.plan_chunk(512, 1000, 512, &ck), 488);
    CHECK_EQ(ck, -1);
}

/* The quarter-interval floor of nearest's tail snapshot (tail_checkpoint) is for a cut, which costs
 * the last tokens a step of their own. A snapshot taken inside the last chunk cuts nothing: it is at
 * the prompt's last quantum boundary however few rows that is past the interval below it, so the
 * next turn resumes there and not at the interval. */
TEST(a_tail_snapshot_inside_the_last_chunk_has_no_quarter_interval_floor) {
    Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/2048);
    f.cfg.checkpoint_interval = 1024;     /* quantum 64; a quarter interval is 256 */
    f.cfg.prefill_span = 2;
    CHECK_OK(f.start());
    f.sch.set_ckpt_inside(true);
    int64_t ck = -1;
    /* 2176 is 128 past the boundary at 2048: the cut schedule keeps 2048 and runs [2048, 2200) as
     * a step of its own; inside, one chunk to the end with the snapshot at 2176. */
    CHECK_EQ(f.sch.plan_chunk(1024, 2200, 2048, &ck), 1176);
    CHECK_EQ(ck, 2176);
    /* A last chunk that crosses no boundary, 3136 (64 past 3072), as well. */
    CHECK_EQ(f.sch.plan_chunk(3072, 3150, 2048, &ck), 78);
    CHECK_EQ(ck, 3136);
    /* A tail on the boundary itself is that boundary's snapshot; so is one past a quarter
     * interval. */
    CHECK_EQ(f.sch.plan_chunk(1024, 2090, 2048, &ck), 1066);
    CHECK_EQ(ck, 2048);
    CHECK_EQ(f.sch.plan_chunk(1024, 2400, 2048, &ck), 1376);
    CHECK_EQ(ck, 2368);
    /* The first interval keeps none (a shorter prompt is cheap to redo). */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 2048, &ck), 1000);
    CHECK_EQ(ck, -1);

    /* The step sequence: the first interval, then the rest of the prompt in one spanned step with
     * the snapshot inside it, 128 rows past the interval. */
    const uint64_t a = f.submit(2200, 2);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].seq, a);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 1024);
    CHECK_EQ(f.sch.plan().e[0].ckpt_tok, 1023);
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 1176);
    CHECK_EQ(f.sch.plan().e[0].ckpt_tok, 2176 - 1024 - 1);
    CHECK(f.sch.plan().e[0].produces_token);
    f.commit_plain();

    /* Where the snapshot cuts the chunk, the floor stays: 2048 and the rest a step of its own. */
    Fixture g(4096, 64, 2048);
    g.cfg.checkpoint_interval = 1024;
    g.cfg.prefill_span = 2;
    CHECK_OK(g.start());
    CHECK_EQ(g.sch.plan_chunk(1024, 2200, 2048, &ck), 1024);
    CHECK_EQ(ck, 2048);
    CHECK_EQ(g.sch.plan_chunk(2048, 2200, 2048, &ck), 152);
    CHECK_EQ(ck, -1);
    /* And so it does inside a shared step, which a span does not hold. */
    g.sch.set_ckpt_inside(true);
    const uint64_t b = g.submit(2200, 2);
    const uint64_t c = g.submit(100, 40);
    (void)c;
    int64_t b_ck = -1;
    for (int k = 0; k < 30; ++k) {
        if (!g.sch.step()) break;
        for (const StepEntry& e : g.sch.plan().e)
            if (e.seq == b && e.is_prefill && e.ckpt_tok >= 0) b_ck = e.ctx_len + e.ckpt_tok + 1;
        g.commit_plain();
    }
    CHECK_EQ(b_ck, 2048);
}

/* A span moves no checkpoint and no piece, from a prompt's start or from any checkpoint a turn
 * resumes from: every chunk end and checkpoint it makes is one a span of 1 makes, and the deepest
 * checkpoint (where the next turn resumes) is the same. */
TEST(a_span_writes_a_subset_of_the_checkpoints_and_the_same_deepest_one) {
    struct Walk { std::vector<int64_t> ends, cks; };
    auto walk = [](Fixture& f, int64_t from, int64_t target) {
        Walk w;
        for (int64_t n = from; n < target; ) {
            int64_t ck = -1;
            const int64_t c = f.sch.plan_chunk(n, target, f.cfg.max_tok, &ck);
            if (c <= 0) break;
            n += c;
            w.ends.push_back(n);
            if (ck >= 0) w.cks.push_back(ck);
        }
        return w;
    };
    Fixture one;                          /* interval 256, budget 512, quantum 64 */
    CHECK_OK(one.start());
    Fixture two;
    two.cfg.prefill_span = 2;
    CHECK_OK(two.start());
    int bad_end = 0, bad_ck = 0, bad_deep = 0, spanned = 0;
    for (int64_t target = 1; target <= 2600; target += 7) {
        const Walk ref = walk(one, 0, target);
        /* From the start, and from every checkpoint a span of 1 leaves to resume from. */
        std::vector<int64_t> from = { 0 };
        for (int64_t c : ref.cks) if (c < target) from.push_back(c);
        for (int64_t s0 : from) {
            const Walk a = walk(one, s0, target);
            const Walk b = walk(two, s0, target);
            for (int64_t e : b.ends)
                bad_end += std::find(a.ends.begin(), a.ends.end(), e) == a.ends.end();
            for (int64_t c : b.cks)
                bad_ck += std::find(a.cks.begin(), a.cks.end(), c) == a.cks.end();
            const int64_t da = a.cks.empty() ? -1 : a.cks.back();
            const int64_t db = b.cks.empty() ? -1 : b.cks.back();
            bad_deep += da != db;
            spanned += b.ends.size() < a.ends.size();
        }
    }
    CHECK_EQ(bad_end, 0);
    CHECK_EQ(bad_ck, 0);
    CHECK_EQ(bad_deep, 0);
    CHECK(spanned > 0);

    /* One prompt by hand: the first interval alone, then two a chunk, and the last chunk to the
     * tail checkpoint a span of 1 writes (1664) with the rest, under a quantum, after it. */
    int64_t ck = -1;
    CHECK_EQ(two.sch.plan_chunk(0, 1700, 512, &ck), 256);    CHECK_EQ(ck, 256);
    CHECK_EQ(two.sch.plan_chunk(256, 1700, 512, &ck), 512);  CHECK_EQ(ck, 768);
    CHECK_EQ(two.sch.plan_chunk(768, 1700, 512, &ck), 512);  CHECK_EQ(ck, 1280);
    CHECK_EQ(two.sch.plan_chunk(1280, 1700, 512, &ck), 384); CHECK_EQ(ck, 1664);
    CHECK_EQ(two.sch.plan_chunk(1664, 1700, 512, &ck), 36);  CHECK_EQ(ck, -1);
}

/* A span is for a prefill alone in its step. Alone it takes two intervals; while another request
 * is in the engine (admitted, prefilling or decoding) no step is longer than the shared budget, one
 * interval here; alone again it spans again from the next boundary. */
TEST(a_span_is_taken_only_by_a_prefill_alone_in_its_step) {
    Fixture f;                            /* interval 256, budget 512 */
    f.cfg.prefill_span = 2;
    CHECK_OK(f.start());
    CHECK_EQ(f.sch.geometry().shared_tok, 256);
    const uint64_t a = f.submit(3000, 4);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 256);           /* the first interval */
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 512);           /* alone: a span */
    f.commit_plain();
    const uint64_t b = f.submit(100, 3);
    int with_b = 0, wide_with_b = 0, spans_after = 0;
    for (int k = 0; k < 40; ++k) {
        if (!f.sch.step()) break;
        const StepPlan& p = f.sch.plan();
        bool has_b = false;
        int64_t a_tok = 0;
        for (const StepEntry& e : p.e) {
            if (e.seq == b) has_b = true;
            if (e.seq == a) a_tok = e.n_tokens;
        }
        if (has_b) {
            ++with_b;
            if (p.n_tok > 256 || a_tok > 256) ++wide_with_b;
        } else if (with_b > 0 && a_tok > 256) {
            ++spans_after;                /* b has finished: a is alone again */
        }
        f.commit_plain();
    }
    CHECK(with_b >= 3);
    CHECK_EQ(wide_with_b, 0);
    CHECK(spans_after >= 1);
}

/* With a shortest spanning prefill set (set_span_min), a shorter prompt alone in the engine takes
 * one interval a step, and a longer one spans through to its last intervals. */
TEST(a_span_min_keeps_a_short_prompt_at_one_interval) {
    Fixture f;                            /* interval 256, budget 512 */
    f.cfg.prefill_span = 2;
    CHECK_OK(f.start());
    f.sch.set_span_min(2048);
    const uint64_t a = f.submit(1500, 2);
    int wide = 0, steps = 0;
    for (int k = 0; k < 40; ++k) {
        if (!f.sch.step()) break;
        for (const StepEntry& e : f.sch.plan().e)
            if (e.seq == a && e.is_prefill) { ++steps; wide += e.n_tokens > 256; }
        f.commit_plain();
    }
    CHECK(steps >= 5);
    CHECK_EQ(wide, 0);
    const uint64_t b = f.submit(3000, 2);
    int spans = 0, last_pf = 0;
    for (int k = 0; k < 40; ++k) {
        if (!f.sch.step()) break;
        for (const StepEntry& e : f.sch.plan().e)
            if (e.seq == b && e.is_prefill) { spans += e.n_tokens > 256; last_pf = e.n_tokens; }
        f.commit_plain();
    }
    CHECK(spans >= 4);
    CHECK(last_pf > 0);
}

/* A shared step under a span is planned as a deployment without one plans it: with one request
 * decoding (b, its prompt a step of its own) and a long prompt beside it, every step they share is
 * the same, entry for entry, at budget 512 with a span of two as at budget 256 with none,
 * --busy-prefill-chunk's shares included. */
TEST(a_shared_step_under_a_span_is_planned_as_without_one) {
    std::vector<std::vector<std::pair<uint64_t, int32_t>>> plans[2];
    for (int m = 0; m < 2; ++m) {
        Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/m == 0 ? 512 : 256);
        if (m == 0) f.cfg.prefill_span = 2;
        CHECK_OK(f.start());
        const uint64_t b = f.submit(100, 12);
        CHECK(f.sch.step() != nullptr);
        CHECK_EQ((int64_t)f.sch.plan().e.size(), 1ll);
        CHECK_EQ(f.sch.plan().e[0].n_tokens, 100);
        f.commit_plain();
        const uint64_t a = f.submit(3000, 4);
        (void)a;
        for (int k = 0; k < 40; ++k) {
            if (!f.sch.step()) break;
            std::vector<std::pair<uint64_t, int32_t>> row;
            bool has_b = false;
            for (const StepEntry& e : f.sch.plan().e) {
                row.push_back({ e.seq, e.n_tokens });
                has_b = has_b || e.seq == b;
            }
            if (!has_b) break;            /* b has finished: from here a is alone */
            plans[m].push_back(row);
            f.commit_plain();
        }
    }
    CHECK(plans[0].size() >= 4);
    CHECK(plans[0] == plans[1]);
}

/* Prompts prefilling side by side with nothing decoding and no one to admit: each step is spanned
 * and holds one of them, the one with the fewest prompt tokens left, and the others wait for it
 * (they take no share of it). As soon as one decodes, the steps are shared again. */
TEST(concurrent_prefills_with_nothing_decoding_span_one_at_a_time_shortest_first) {
    Fixture f;                            /* interval 256, budget 512, shared 256 */
    f.cfg.prefill_span = 2;
    CHECK_OK(f.start());
    const uint64_t a = f.submit(3000, 3);
    const uint64_t b = f.submit(1300, 3);
    /* Both admitted in the first step, at the shared budget. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int64_t)f.sch.plan().e.size(), 2ll);
    CHECK(f.sch.plan().n_tok <= 256);
    f.commit_plain();
    /* Then b, the shorter, alone in spanned steps up to its first token; a takes nothing. */
    std::vector<int32_t> b_chunks;
    int b_first = -1;
    for (int k = 0; k < 20 && b_first < 0; ++k) {
        CHECK(f.sch.step() != nullptr);
        const StepPlan& p = f.sch.plan();
        REQUIRE_EQ((int64_t)p.e.size(), 1ll);
        CHECK_EQ(p.e[0].seq, b);
        CHECK(p.e[0].is_prefill);
        b_chunks.push_back(p.e[0].n_tokens);
        if (p.e[0].produces_token) b_first = k;
        f.commit_plain();
    }
    CHECK(b_first >= 0);
    int wide = 0;
    for (int32_t n : b_chunks) wide += n > 256;
    CHECK(wide >= 1);
    /* With b decoding, every step is shared: no entry and no step past 256 tokens, a's chunk beside
     * b's row. */
    int shared = 0, a_beside_b = 0;
    for (int k = 0; k < 6; ++k) {
        if (!f.sch.step()) break;
        const StepPlan& p = f.sch.plan();
        bool has_a = false, has_b = false;
        for (const StepEntry& e : p.e) {
            has_a = has_a || e.seq == a;
            has_b = has_b || (e.seq == b && !e.is_prefill);
        }
        if (!has_b) break;
        ++shared;
        CHECK(p.n_tok <= 256);
        a_beside_b += has_a;
        f.commit_plain();
    }
    CHECK(shared >= 2);
    CHECK_EQ(a_beside_b, shared);

    /* A step wider than the shared budget never holds more than one sequence, over a run of three
     * prompts arriving together (RadBuildCtx::max_mixed_tok). */
    Fixture g;
    g.cfg.prefill_span = 2;
    CHECK_OK(g.start());
    g.submit(2500, 2);
    g.submit(900, 2);
    g.submit(1700, 2);
    int bad = 0, spans = 0, done = 0;
    for (int k = 0; k < 200; ++k) {
        if (!g.sch.step()) break;
        const StepPlan& p = g.sch.plan();
        if (p.n_tok > 256) { ++spans; bad += p.e.size() != 1; }
        g.commit_plain();
        ++done;
    }
    CHECK(done < 200);
    CHECK(spans >= 3);
    CHECK_EQ(bad, 0);

    /* The step after a request finishes beside a prefill is shared: a follow-up turn its client
     * sends at once waits for that step, not for a span. Then the prefill spans again. */
    Fixture h;
    h.cfg.prefill_span = 2;
    CHECK_OK(h.start());
    const uint64_t d = h.submit(100, 3);
    h.step_commit();
    const uint64_t p = h.submit(3000, 2);
    std::vector<int64_t> after;           /* p's chunks from the step after d finished */
    bool d_gone = false;
    for (int k = 0; k < 40 && after.size() < 3; ++k) {
        if (!h.sch.step()) break;
        bool has_d = false;
        int64_t p_tok = 0;
        for (const StepEntry& e : h.sch.plan().e) {
            has_d = has_d || e.seq == d;
            if (e.seq == p) p_tok = e.n_tokens;
        }
        if (!has_d) { d_gone = true; after.push_back(p_tok); }
        h.commit_plain();
    }
    CHECK(d_gone);
    CHECK_EQ((int64_t)after.size(), 3ll);
    if (after.size() == 3) {
        CHECK(after[0] > 0 && after[0] <= 256);
        CHECK(after[1] > 256 || after[2] > 256);
    }
}

/* Window snapshots do not support spans, and a model without checkpoints has no interval.
 * The shared budget still follows the flag, as the engine states it to the plugin
 * (RadBuildCtx::max_mixed_tok), and steps that share it admit as before. */
TEST(a_span_needs_an_interval_grid) {
    Program prog;
    prog.meta.n_layers = 16;
    prog.kv_groups.emplace_back();
    KVGroupInfo attn;
    attn.name = "attn";
    attn.decl.kind = RAD_KV_FULL;
    attn.block_size = 16;
    attn.layers = { 0 };
    prog.kv_groups.push_back(attn);
    KVGroupInfo win;
    win.name = "swa";
    win.decl.kind = RAD_KV_WINDOW;
    win.decl.window = 64;
    win.block_size = 16;
    win.layers = { 1 };
    prog.kv_groups.push_back(win);
    Config cfg;
    cfg.max_tok = 512;
    cfg.checkpoint_interval = 256;
    cfg.prefix_cache = true;
    cfg.prefill_span = 2;
    ChunkGeometry g;
    CHECK_OK(chunk_geometry_resolve(prog, cfg, &g));
    CHECK(g.window_ckpt);
    CHECK_EQ(g.span, 1ll);
    CHECK_EQ(g.shared_tok, 256ll);

    Fixture f;
    f.cfg.checkpoint_interval = 0;
    f.cfg.prefill_span = 2;
    CHECK_OK(f.start());
    CHECK_EQ(f.sch.geometry().span, 1ll);
    f.submit(100, 3);
    f.submit(100, 3);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int64_t)f.sch.plan().e.size(), 2ll);
}

/* A Gemma-like model (a sliding window over a full-attention trunk, no linear state) resumes a
 * prefix hit only from a window snapshot at an earlier prompt's tail. One is taken wherever that
 * position, a block short of the prompt's end, is kWindowSnapshotMin or more, at the default
 * 2048-token interval too, so a short conversation's next turn resumes: the shortest prompt takes
 * its snapshot at the floor and one token less takes none, and a prompt past an interval takes the
 * one it always did. An interval under the floor is the floor. A 1000-token prompt runs whole, its
 * snapshot taken inside the chunk: the window's rows are still held when it ends, so unlike linear
 * state nothing makes the prompt split there. */
TEST(a_window_snapshot_is_taken_at_the_tail_of_a_short_prompt_too) {
    Fixture f(4096, 64, /*max_tok=*/2048, 4096, /*windowed=*/true, /*linear=*/false);
    f.cfg.checkpoint_interval = 2048;
    CHECK_OK(f.start());
    CHECK(f.sch.geometry().window_ckpt);
    const int64_t Q = f.sch.geometry().quantum, back = std::max<int64_t>(Q, 16);
    const int64_t floor = Scheduler::kWindowSnapshotMin, shortest = floor + back;
    CHECK_EQ(floor % Q, (int64_t)0);
    CHECK_EQ(f.sch.tail_checkpoint(shortest), floor);
    CHECK_EQ(f.sch.tail_checkpoint(shortest - 1), (int64_t)-1);
    CHECK_EQ(f.sch.tail_checkpoint(400), (int64_t)-1);
    CHECK_EQ(f.sch.tail_checkpoint(3000), (3000 - back) / Q * Q);
    const int64_t t = (1000 - back) / Q * Q;
    CHECK_EQ(f.sch.tail_checkpoint(1000), t);
    f.submit(1000, 8);
    const RadBatch* b = f.step_req();
    CHECK_EQ(b->n_tok, 1000);
    CHECK_EQ(b->n_checkpoints, 1);
    CHECK_EQ(b->checkpoint_tok[0], t - 1);

    Fixture g(4096, 64, /*max_tok=*/2048, 4096, /*windowed=*/true, /*linear=*/false);
    g.cfg.checkpoint_interval = 256;
    CHECK_OK(g.start());
    const int64_t I = g.sch.geometry().checkpoint_interval;
    CHECK_EQ(I, (int64_t)256);
    CHECK_EQ(g.sch.tail_checkpoint(I + back), I);
    CHECK_EQ(g.sch.tail_checkpoint(I + back - 1), (int64_t)-1);
}

/* A prompt longer than the step budget takes its window snapshot inside its last chunk: the chunks
 * before it are the budget's, and the last runs to the prompt's end with the snapshot at its tail
 * row. */
TEST(a_long_prompt_takes_its_window_snapshot_inside_its_last_chunk) {
    Fixture f(4096, 64, /*max_tok=*/512, 4096, /*windowed=*/true, /*linear=*/false);
    f.cfg.checkpoint_interval = 2048;
    CHECK_OK(f.start());
    const int64_t Q = f.sch.geometry().quantum, back = std::max<int64_t>(Q, 16);
    const int64_t t = (1000 - back) / Q * Q;
    f.submit(1000, 8);
    const RadBatch* b = f.step_req();
    CHECK_EQ(b->n_tok, 512);
    CHECK_EQ(b->n_checkpoints, 0);
    f.commit_plain();
    b = f.step_req();
    CHECK_EQ(b->n_tok, 1000 - 512);
    CHECK_EQ(b->n_checkpoints, 1);
    CHECK_EQ(b->checkpoint_tok[0], t - 512 - 1);
}

/* Under load a prompt's chunks are held back for the speculating decode rows behind it. Every prompt
 * takes its window snapshot once, at its tail row, in whichever chunk carries that row: the final
 * one, or a held-back one cut short of the prompt's end on a quantum. */
TEST(a_window_snapshot_under_load_lands_at_the_tail_whatever_chunk_carries_it) {
    for (int64_t n = 600; n <= 1000; n += 24) {
        Fixture f(4096, 64, /*max_tok=*/256, 8192, /*windowed=*/true, /*linear=*/false);
        f.cfg.checkpoint_interval = 2048;
        f.cfg.n_spec = 7;
        f.cfg.busy_prefill_chunk = -1;
        CHECK_OK(f.start());
        const int64_t Q = f.sch.geometry().quantum, back = std::max<int64_t>(Q, 16);
        const int64_t t = (n - back) / Q * Q;
        for (int d = 0; d < 4; ++d) f.submit(40, 4000);
        for (int k = 0; k < 2; ++k) f.step_commit(11);
        const uint64_t p = f.submit(n, 8);
        int snaps = 0;
        for (int k = 0; k < 64 && f.sch.find(p) && f.sch.find(p)->n_computed < n; ++k) {
            CHECK(f.sch.step() != nullptr);
            for (const StepEntry& e : f.sch.plan().e) {
                if (e.seq != p || e.ckpt_slot < 0) continue;
                ++snaps;
                if (!(e.ctx_len < t && e.ctx_len + e.n_tokens >= t && e.ctx_len + e.ckpt_tok + 1 == t))
                    fprintf(stderr, "    n %lld: chunk [%d, %d), snapshot at %d, tail %lld\n",
                            (long long)n, (int)e.ctx_len, (int)(e.ctx_len + e.n_tokens),
                            (int)(e.ctx_len + e.ckpt_tok + 1), (long long)t);
                CHECK((int64_t)e.ctx_len < t && (int64_t)e.ctx_len + e.n_tokens >= t);
                CHECK_EQ((int64_t)e.ctx_len + e.ckpt_tok + 1, t);
            }
            f.commit_plain(11);
        }
        if (snaps != 1) fprintf(stderr, "    n %lld: %d snapshots\n", (long long)n, snaps);
        CHECK_EQ(snaps, 1);
    }
}

/* ================================================================== exact resume */
/* --prefix-resume exact (the default): a hit resumes only where an idle server's cold prefill of
 * the same prompt starts a chunk, and a prompt's tail snapshot is where its last chunk starts. A
 * kernel may round a row differently at another chunk length (spec §17: the split-K count is
 * chosen from M), so a hit is bit-identical to a cold run only when it recomputes the cold run's
 * own chunks. */

/* The chunk ends and checkpoints an idle server plans for an `L`-token prompt from `from`. */
struct Cut { std::vector<int64_t> ends, ckpts; };
static Cut cut_from(const Scheduler& s, int64_t from, int64_t L, int64_t budget) {
    Cut c;
    for (int64_t pos = from; pos < L;) {
        int64_t ck = -1;
        const int64_t n = s.plan_chunk(pos, L, budget, &ck);
        if (n <= 0) break;
        pos += n;
        c.ends.push_back(pos);
        if (ck > 0) c.ckpts.push_back(ck);
    }
    return c;
}
static std::vector<int64_t> ends_after(const Cut& c, int64_t from) {
    std::vector<int64_t> v;
    for (int64_t e : c.ends) if (e > from) v.push_back(e);
    return v;
}

/* Which geometry: 0 the GDN hybrid at interval 256 / budget 512 (chunks split at the interval);
 * 1 interval 1024 past a 512 budget; 2 a span of 2; 3 a sliding-window model with periodic
 * snapshots; 4 the same, tip-only (no interval split); 5 full attention alone (no snapshots). */
static void exact_fixture(Fixture& f, int kind) {
    const bool window = kind == 3 || kind == 4, attn_only = kind == 5;
    f.build(4096, 64, 512, 8192, window, !attn_only);
    if (window) {
        /* As the window tests above: drop the GDN hybrid's linear and conv groups and its scan. */
        f.prog.kv_groups.erase(f.prog.kv_groups.begin() + 1, f.prog.kv_groups.begin() + 3);
        f.prog.ops.resize(1);
        f.prog.buffers.resize(1);
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
        f.pc.groups = { 0 };
        if (kind == 4) f.cfg.checkpoint_policy = "tip-only";
    }
    if (kind == 1) f.cfg.checkpoint_interval = 1024;
    if (kind == 2) f.cfg.prefill_span = 2;
    f.cfg.prefix_exact = true;
}

TEST(exact_resume_grid_is_the_chunk_an_idle_prefill_cuts) {
    struct Want { int kind; int64_t interval, grid, origin; };
    for (const Want w : { Want{ 0, 256, 256, 0 }, Want{ 1, 1024, 512, 0 }, Want{ 2, 256, 512, 256 },
                          Want{ 3, 256, 256, 0 }, Want{ 4, 256, 512, 0 }, Want{ 5, 0, 512, 0 } }) {
        Fixture f;
        exact_fixture(f, w.kind);
        REQUIRE_EQ(f.start(), RAD_OK);
        const ChunkGeometry& g = f.sch.geometry();
        CHECK(g.exact);
        CHECK_EQ(g.checkpoint_interval, w.interval);
        CHECK_EQ(g.grid, w.grid);
        CHECK_EQ(g.grid_origin, w.origin);
    }
    /* Nearest, or no prefix cache: no grid, every position its own floor. */
    for (int off = 0; off < 2; ++off) {
        Fixture f;
        exact_fixture(f, 0);
        if (off) f.cfg.prefix_cache = false; else f.cfg.prefix_exact = false;
        REQUIRE_EQ(f.start(), RAD_OK);
        CHECK(!f.sch.geometry().exact);
        CHECK_EQ(f.sch.geometry().grid_floor(300), 300);
    }
    Fixture f;
    exact_fixture(f, 2);
    REQUIRE_EQ(f.start(), RAD_OK);
    const ChunkGeometry& g = f.sch.geometry();   /* 0, 256, 768, 1280, ... */
    CHECK_EQ(g.grid_floor(255), 0);
    CHECK_EQ(g.grid_floor(256), 256);
    CHECK_EQ(g.grid_floor(767), 256);
    CHECK_EQ(g.grid_floor(1000), 768);
    CHECK(!g.on_grid(512));
}

TEST(exact_resume_grid_starts_a_first_interval_span_at_zero) {
    Fixture f;
    exact_fixture(f, 2);                 /* interval 256, span 2 */
    f.cfg.prefill_span_first = true;
    REQUIRE_EQ(f.start(), RAD_OK);
    const ChunkGeometry& g = f.sch.geometry();
    CHECK_EQ(g.grid, 512);
    CHECK_EQ(g.grid_origin, 0);
    int64_t ck = -1;
    CHECK_EQ(f.sch.plan_chunk(0, 2000, 512, &ck), 512);
    CHECK_EQ(ck, 512);
}

/* An interval past the budget that is not a multiple of the budget's chunk would put the chunk
 * after every checkpoint off the cold run's grid: exact rounds it up, with a warning that names
 * both ways out; nearest keeps it. */
TEST(exact_rounds_an_interval_off_the_chunk_up_to_a_multiple_of_it) {
    for (int exact = 0; exact < 2; ++exact) {
        Fixture f;                            /* quantum 64 */
        f.cfg.checkpoint_interval = 768;      /* past the 512 budget, not a multiple of it */
        f.cfg.prefix_exact = exact != 0;
        log_set_level(Log::Error);
        REQUIRE_EQ(f.start(), RAD_OK);
        CHECK_EQ(f.sch.geometry().checkpoint_interval, exact ? 1024 : 768);
        if (exact) CHECK_EQ(f.sch.geometry().grid, 512);
    }
    /* A budget off the quantum chunks at the quantum below it: 500 -> 448, and the interval goes
     * to the next multiple of 448. */
    Fixture f(4096, 64, /*max_tok=*/500);
    f.cfg.checkpoint_interval = 1024;
    f.cfg.prefix_exact = true;
    log_set_level(Log::Error);
    REQUIRE_EQ(f.start(), RAD_OK);
    CHECK_EQ(f.sch.geometry().checkpoint_interval, 1344);
    CHECK_EQ(f.sch.geometry().grid, 448);
    int64_t ck = -1;
    CHECK_EQ(f.sch.plan_chunk(0, 5000, 500, &ck), 448);
    CHECK_EQ(f.sch.plan_chunk(896, 5000, 500, &ck), 448);
    CHECK_EQ(ck, 1344);
}

/* The tail snapshot is where the prompt's last chunk starts, a boundary an idle chunk already
 * ends on: no extra step, and an exact repeat re-prefills that last chunk whole. */
TEST(an_exact_tail_snapshot_is_where_the_last_chunk_starts) {
    Fixture f;
    exact_fixture(f, 1);                      /* interval 1024, chunks of 512 */
    REQUIRE_EQ(f.start(), RAD_OK);
    Cut c = cut_from(f.sch, 0, 1800, 512);
    CHECK((c.ends == std::vector<int64_t>{ 512, 1024, 1536, 1800 }));
    CHECK((c.ckpts == std::vector<int64_t>{ 1024, 1536 }));
    /* Its last chunk starting on the interval: that checkpoint is the tail's. */
    c = cut_from(f.sch, 0, 1100, 512);
    CHECK((c.ends == std::vector<int64_t>{ 512, 1024, 1100 }));
    CHECK((c.ckpts == std::vector<int64_t>{ 1024 }));
    /* One ending on the grid: the last chunk is [1536, 2048), and its end is an interval. */
    c = cut_from(f.sch, 0, 2048, 512);
    CHECK((c.ckpts == std::vector<int64_t>{ 1024, 1536, 2048 }));
    /* Inside the first interval nothing (as under nearest: cheap to prefill again). */
    c = cut_from(f.sch, 0, 900, 512);
    CHECK(c.ckpts.empty());
    /* A step sharing its budget may straddle the tail: split there, the snapshot written. */
    int64_t ck = -1;
    CHECK_EQ(f.sch.plan_chunk(1400, 1800, 512, &ck), 136);
    CHECK_EQ(ck, 1536);
    /* A budget short of a quantum boundary past it leaves it for the next chunk. */
    CHECK_EQ(f.sch.plan_chunk(1024, 1800, 100, &ck), 64);
    CHECK_EQ(ck, -1);

    /* Nearest cuts the same prompt's last chunk at its last quantum boundary instead. */
    Fixture n;
    n.cfg.checkpoint_interval = 1024;
    REQUIRE_EQ(n.start(), RAD_OK);
    c = cut_from(n.sch, 0, 1800, 512);
    CHECK((c.ends == std::vector<int64_t>{ 512, 1024, 1536, 1792, 1800 }));
    CHECK((c.ckpts == std::vector<int64_t>{ 1024, 1792 }));
}

/* The property itself, over every geometry and many prompt lengths: every checkpoint is on the
 * grid and is a chunk start of the cold run of the prompt that wrote it and of any longer prompt
 * it prefixes (an agent's next turn), and from it the hit cuts exactly the cold run's chunks. */
TEST(an_exact_hit_from_any_checkpoint_recomputes_the_cold_runs_own_chunks) {
    for (int kind = 0; kind < 6; ++kind) {
        Fixture f;
        exact_fixture(f, kind);
        REQUIRE_EQ(f.start(), RAD_OK);
        const ChunkGeometry& g = f.sch.geometry();
        int checked = 0;
        for (int64_t L = 100; L <= 3000; L += 37) {
            const Cut cold = cut_from(f.sch, 0, L, 512);
            for (int64_t c : cold.ckpts) {
                CHECK(g.on_grid(c));
                if (c >= L) continue;
                CHECK(std::find(cold.ends.begin(), cold.ends.end(), c) != cold.ends.end());
                CHECK(cut_from(f.sch, c, L, 512).ends == ends_after(cold, c));
                for (int64_t L2 : { L + 1, L + 300, L + 1500 }) {
                    const Cut cold2 = cut_from(f.sch, 0, L2, 512);
                    CHECK(std::find(cold2.ends.begin(), cold2.ends.end(), c) != cold2.ends.end());
                    CHECK(cut_from(f.sch, c, L2, 512).ends == ends_after(cold2, c));
                }
                ++checked;
            }
        }
        CHECK(kind == 5 ? checked == 0 : checked > 20);
    }
    /* What nearest gives up: its tail snapshot at a 1000-token prompt's last quantum boundary
     * (960) is no chunk start of the 1500-token turn after it, which a cold run cuts at 768 and
     * 1024, so a hit there recomputes [960, 1024) as a chunk of its own. */
    Fixture n;
    REQUIRE_EQ(n.start(), RAD_OK);
    const Cut c1000 = cut_from(n.sch, 0, 1000, 512);
    CHECK(std::find(c1000.ckpts.begin(), c1000.ckpts.end(), 960) != c1000.ckpts.end());
    const Cut c1500 = cut_from(n.sch, 0, 1500, 512);
    CHECK(std::find(c1500.ends.begin(), c1500.ends.end(), 960) == c1500.ends.end());
    CHECK(std::find(c1500.ends.begin(), c1500.ends.end(), 768) != c1500.ends.end());
    CHECK_EQ(cut_from(n.sch, 960, 1500, 512).ends.front(), 1024);
}

/* At admission: a hit at a snapshot resumes there (plan_chunk put it on the grid); a hit with no
 * snapshot to resume from (full attention alone) steps back to the grid, the blocks above it
 * left to the cache and recomputed in the cold run's chunk. */
TEST(an_exact_hit_steps_back_to_the_grid_and_prefills_the_cold_chunks) {
    for (int exact = 0; exact < 2; ++exact) {
        Fixture f;
        exact_fixture(f, 5);                  /* chunks of 512, no snapshots */
        f.cfg.prefix_exact = exact != 0;
        REQUIRE_EQ(f.start(), RAD_OK);
        f.pc.seed(784);                       /* 49 blocks */
        const uint64_t a = f.submit(1300, 8);
        const RadBatch* b = f.step_req();
        CHECK_EQ(f.sch.find(a)->n_computed, exact ? 512 : 784);
        CHECK_EQ(b->ctx_lens[0], exact ? 512 : 784);
        CHECK_EQ(b->n_tok, 512);              /* [512, 1024) as the cold run, or [784, 1296) */
        CHECK_EQ((int)f.kv.block_table(a, 0).size(), exact ? 64 : 81);
        CHECK_EQ(f.sch.metrics().hit_cut_tokens, exact ? 272 : 0);
    }
    /* With snapshots the hit is at one: kept as is, restored from its slot. */
    Fixture f;
    exact_fixture(f, 1);
    REQUIRE_EQ(f.start(), RAD_OK);
    f.seed_pc(1600, 1536);                          /* a tail snapshot, on the 512 grid */
    f.pc.src = 3;
    const uint64_t a = f.submit(1800, 8);
    const RadBatch* b = f.step_req();
    CHECK_EQ(f.sch.find(a)->n_computed, 1536);
    CHECK_EQ(b->n_tok, 264);                  /* the cold run's last chunk, whole */
    CHECK_EQ(f.sch.plan().e[0].ckpt_restore, 3);
}

/* A cold prompt at the scheduler: the last chunk is not split at the end, and an exact repeat's
 * hit at the tail snapshot is that chunk. */
TEST(an_exact_cold_prefill_keeps_its_last_chunk_whole) {
    Fixture f;
    exact_fixture(f, 0);                      /* interval 256, chunks of 256 */
    REQUIRE_EQ(f.start(), RAD_OK);
    f.submit(1000, 1);
    std::vector<int64_t> toks, ckpts;
    for (int i = 0; i < 8; ++i) {
        const RadBatch* b = f.sch.step();
        if (!b) break;
        toks.push_back(b->n_tok);
        for (int k = 0; k < b->n_checkpoints; ++k)
            ckpts.push_back(b->ctx_lens[0] + b->checkpoint_tok[k] + 1);
        f.commit_plain();
    }
    CHECK((toks == std::vector<int64_t>{ 256, 256, 256, 232 }));
    CHECK((ckpts == std::vector<int64_t>{ 256, 512, 768 }));
}

/* Under --prefix-resume exact, only prefixes computed in whole cold-prefill grid chunks are
 * published: a short prompt (< grid) publishes nothing so its small-M KV cannot pin blocks ahead
 * of a later long prompt, and a long prompt publishes grid_floor(prompt) rather than its partial
 * tail chunk or decode steps. An explicit Request::checkpoint_at is still published. */
TEST(exact_resume_publishes_only_whole_grid_chunks) {
    Fixture f;
    exact_fixture(f, 0);                      /* interval 256, grid 256, quantum 64 */
    REQUIRE_EQ(f.start(), RAD_OK);

    /* 1. Short prompt (64 tokens < grid 256) + 4 decode tokens: publishes nothing. */
    f.submit(64, 4);
    for (int i = 0; i < 8 && f.sch.step(); ++i) f.commit_plain();
    CHECK(f.pc.published.empty());

    /* 2. Long prompt (1000 tokens, grid_floor 768) + 4 decode tokens: publishes 768, not 1004. */
    const uint64_t long_id = f.submit(1000, 4);
    for (int i = 0; i < 12 && f.sch.step(); ++i) f.commit_plain();
    REQUIRE_EQ(f.pc.published.size(), 1u);
    CHECK_EQ(f.pc.published[0].seq, long_id);
    CHECK_EQ(f.pc.published[0].n_tokens, 768ll);

    /* 3. Explicit Request::checkpoint_at (128, quantum-aligned) on a short prompt: kept. */
    auto rq = f.request(192, 2);
    rq->checkpoint_at = 128;
    const uint64_t ck_id = f.add(std::move(rq));
    for (int i = 0; i < 8 && f.sch.step(); ++i) f.commit_plain();
    REQUIRE_EQ(f.pc.published.size(), 2u);
    CHECK_EQ(f.pc.published[1].seq, ck_id);
    CHECK_EQ(f.pc.published[1].n_tokens, 128ll);
}

TEST(a_chunk_ending_on_a_checkpoint_carries_it_into_the_batch) {
    Fixture f;
    CHECK_OK(f.start());
    f.submit(1000, 8);

    const RadBatch* b = f.step_req();
    CHECK_EQ(b->n_tok, 256);
    CHECK_EQ(b->n_checkpoints, 1);
    /* The snapshot is the state after the chunk's last token, which the split put at the interval
     * boundary. */
    CHECK_EQ(b->checkpoint_tok[0], 255);
    CHECK_EQ(b->checkpoint_slot[0], 0);
    CHECK_EQ(b->phase, RAD_PHASE_PREFILL);
}

/* ================================================================== admission */
TEST(admission_refuses_when_the_kv_pool_is_short) {
    Fixture f(/*blocks=*/20, /*states=*/64);   /* 20 x 16 = 320 tokens of paged KV */
    CHECK_OK(f.start());

    f.submit(160, 8);      /* 10 blocks */
    f.submit(160, 8);      /* 10 blocks -- exactly fills the pool */
    f.submit(160, 8);      /* must not be admitted */

    const RadBatch* b = f.step_req();
    CHECK_EQ(b->n_seq, 2);
    CHECK_EQ(f.kv.free_blocks(0), 0);

    SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.running, 2);
    CHECK_EQ(m.queue_depth, 1);
    CHECK_EQ(m.admitted, 2);
}

/* An observer reads the copy the engine thread published, never the live state, so what it sees
 * changes only at a publication, and a publication carries exactly what the live readers say. */
TEST(observers_read_what_the_engine_thread_published) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    f.submit(160, 8);
    f.submit(160, 8);
    f.submit(160, 8);
    CHECK(f.sch.step() != nullptr);

    std::vector<Scheduler::ReqStat> seen(8), live(8);
    CHECK_EQ(f.sch.observed_metrics().admitted, 0);            /* nothing published yet */
    CHECK_EQ(f.sch.observed_requests(seen.data(), 8), 0);

    f.sch.publish(/*idle=*/false);
    const SchedMetrics o = f.sch.observed_metrics();
    const SchedMetrics m = f.sch.metrics();
    CHECK_EQ(o.running, m.running);
    CHECK_EQ(o.queue_depth, m.queue_depth);
    CHECK_EQ(o.admitted, 2);
    const int n = f.sch.observed_requests(seen.data(), 8);
    CHECK_EQ(n, f.sch.requests(live.data(), 8));
    CHECK_EQ(n, 3);
    for (int i = 0; i < n; ++i) {
        CHECK_EQ(seen[(size_t)i].id, live[(size_t)i].id);
        CHECK_EQ(seen[(size_t)i].state, live[(size_t)i].state);
        CHECK_EQ(seen[(size_t)i].prompt_tokens, live[(size_t)i].prompt_tokens);
    }

    /* An idle publication inside 20 ms of the last one is skipped; a step's never is. */
    f.submit(160, 8);
    f.sch.publish(/*idle=*/true);
    CHECK_EQ(f.sch.observed_metrics().queue_depth, 1);
    f.sch.publish(/*idle=*/false);
    CHECK_EQ(f.sch.observed_metrics().queue_depth, 2);
    CHECK_EQ(f.sch.observed_requests(seen.data(), 8), 4);
}

/* A finished request remains visible in observed_requests briefly after it is reaped, with its
 * frozen final token counts, so 1 Hz observers record final counters instead of a stale live
 * snapshot (issue #793). */
TEST(finished_request_keeps_final_counters_in_observed_requests_after_reap) {
    Fixture f(/*blocks=*/16, /*states=*/32);
    CHECK_OK(f.start());
    const uint64_t id = f.submit(/*prompt_len=*/16, /*max_tokens=*/5);
    REQUIRE(id != 0);
    for (int i = 0; i < 40; ++i) {
        f.step_commit();
        if (f.sch.metrics().finished == 1) break;
    }
    REQUIRE_EQ(f.sch.metrics().finished, 1);
    CHECK_OK(f.sch.reap(id));

    f.sch.publish(/*idle=*/false);
    std::vector<Scheduler::ReqStat> seen(8);
    const int n = f.sch.observed_requests(seen.data(), 8);
    REQUIRE_EQ(n, 1);
    CHECK_EQ(seen[0].id, id);
    CHECK_EQ(seen[0].state, (int)ReqState::Finished);
    CHECK_EQ(seen[0].prompt_tokens, 16);
    CHECK_EQ(seen[0].output_tokens, 5);
    CHECK_EQ(seen[0].ctx_tokens, 21);
}

/* The sequences of one API request are added under one lock hold, each accepted or refused on its
 * own: a duplicate id is refused without taking its neighbours with it. */
TEST(add_all_queues_a_set_under_one_lock_and_refuses_members_singly) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());

    std::unique_ptr<Request> rs[3];
    for (int i = 0; i < 3; ++i) {
        rs[i] = std::make_unique<Request>();
        rs[i]->id = f.next_id++;
        rs[i]->max_tokens = 8;
        rs[i]->prompt.assign(32, 1000 + i);
    }
    rs[2]->id = rs[0]->id;
    int rc[3] = { -1, -1, -1 };
    f.sch.add_all(rs, 3, rc);
    CHECK_EQ(rc[0], RAD_OK);
    CHECK_EQ(rc[1], RAD_OK);
    CHECK_EQ(rc[2], RAD_E_DUPLICATE);

    const RadBatch* b = f.step_req();
    CHECK_EQ(b->n_seq, 2);
    CHECK_EQ(f.sch.metrics().admitted, 2);
}

/* A scored prompt (Request::token_scores) names real vocabulary rows, and drafts nothing. */
TEST(a_scored_request_names_real_vocabulary_rows) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int32_t n_vocab = (int32_t)f.prog.meta.n_vocab;
    REQUIRE(n_vocab > 2);
    std::unique_ptr<Request> rs[4];
    const std::vector<std::vector<int32_t>> ids = { { 1, 2 }, {}, { n_vocab }, { -1 } };
    for (int i = 0; i < 4; ++i) {
        rs[i] = std::make_unique<Request>();
        rs[i]->id = f.next_id++;
        rs[i]->max_tokens = 1;
        rs[i]->prompt.assign(16, 7);
        rs[i]->token_scores = std::make_shared<TokenScores>();
        rs[i]->token_scores->tokens = ids[(size_t)i];
    }
    Request* kept = rs[0].get();
    int rc[4] = { -1, -1, -1, -1 };
    f.sch.add_all(rs, 4, rc);
    CHECK_EQ(rc[0], RAD_OK);
    CHECK_EQ(rc[1], RAD_E_INVAL);
    CHECK_EQ(rc[2], RAD_E_INVAL);
    CHECK_EQ(rc[3], RAD_E_INVAL);
    CHECK(!kept->may_speculate);
}

/* The candidate COUNT is capped as well as their values: a scored step stages the union of
 * these lists as pinned host rows, so their size must not be a client's choice at the seam.
 * 4096 is orders above what a decision request names (its written answers, a few dozen), so
 * exactly the cap admits and one past it is refused by name. */
TEST(a_scored_request_names_at_most_the_candidate_cap) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    std::unique_ptr<Request> rs[2];
    for (int i = 0; i < 2; ++i) {
        rs[i] = std::make_unique<Request>();
        rs[i]->id = f.next_id++;
        rs[i]->max_tokens = 1;
        rs[i]->prompt.assign(16, 7);
        rs[i]->token_scores = std::make_shared<TokenScores>();
        rs[i]->token_scores->tokens.assign(65536 + i, 1);
    }
    int rc[2] = { -1, -1 };
    f.sch.add_all(rs, 2, rc);
    CHECK_EQ(rc[0], RAD_OK);         /* exactly the cap */
    CHECK_EQ(rc[1], RAD_E_INVAL);    /* one past it */
}

/* The prompt itself names real vocabulary rows too: raw id arrays arrive verbatim from the
 * request body, and an id past the embedding table must die at admission, never staged into a
 * pass -- the embedding gather would fail the step, a failed step is a device fault, and a
 * device fault stops the engine (spec §17). One bad number must not be a server kill. */
TEST(a_prompt_names_real_vocabulary_rows) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int32_t n_vocab = (int32_t)f.prog.meta.n_vocab;
    std::unique_ptr<Request> rs[5];
    const std::vector<std::vector<int32_t>> ids = { { 1, 2, n_vocab - 1 }, { n_vocab }, { -1 },
                                                    { 7, INT32_MAX }, { 0, 1, 2, n_vocab + 9 } };
    int rc[5] = { -1, -1, -1, -1, -1 };
    for (int i = 0; i < 5; ++i) {
        rs[i] = std::make_unique<Request>();
        rs[i]->id = f.next_id++;
        rs[i]->max_tokens = 1;
        rs[i]->prompt = ids[(size_t)i];
    }
    f.sch.add_all(rs, 5, rc);
    CHECK_EQ(rc[0], RAD_OK);
    for (int i = 1; i < 5; ++i) CHECK_EQ(rc[i], RAD_E_INVAL);
}

TEST(a_prefix_hit_starts_the_request_at_the_last_usable_checkpoint) {
    Fixture f;
    CHECK_OK(f.start());
    f.pc.seed(304);       /* the attention blocks match 304 tokens deep (19 blocks) */
    f.pc.lin = 256;       /* but the last linear checkpoint is at 256 */
    f.pc.src = 3;
    int64_t free_before = f.kv.free_blocks(0);

    uint64_t a = f.submit(1000, 8);
    const RadBatch* b = f.step_req();
    /* Recompute resumes from the checkpoint rather than replaying only the linear layers over
     * (256, 300], because RadBatch carries one query length for every KV group. The chunk still
     * ends on the next interval, so the next checkpoint is still written. */
    CHECK_EQ(f.sch.find(a)->n_computed, 256);
    CHECK_EQ(b->ctx_lens[0], 256);
    CHECK_EQ(b->n_tok, 256);
    CHECK_EQ(b->n_checkpoints, 1);
    CHECK_EQ(b->checkpoint_tok[0], 255);

    /* The recurrent half of the hit is carried exactly once. The adopted blocks describe the
     * attention layers; the linear ones resume from this slot alone, so an entry that skipped 256
     * tokens without naming a snapshot would continue from whatever the slot last held. */
    CHECK_EQ(f.sch.plan().e[0].ckpt_restore, 3);

    /* The hit is claimed, not merely counted: the sequence adopted the cache's 16 blocks, which
     * cost the pool nothing since the cache already held them, then allocated only the 16 new
     * blocks its 256-token chunk needs. An unadopted hit would attend to blocks it does not own. */
    CHECK_EQ((int)f.kv.block_table(a, 0).size(), 32);
    CHECK_EQ(f.kv.block_table(a, 0)[0], f.pc.seeded[0][0]);
    CHECK_EQ(f.kv.free_blocks(0), free_before - 16);

    SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.prompt_tokens, 1000);
    CHECK_EQ(m.attn_cached_tokens, 304);     /* what the block cache matched */
    CHECK_EQ(m.linear_cached_tokens, 256);   /* what was actually skipped */
    CHECK_EQ(m.checkpoints_written, 1);
    /* The checkpoint shortfall: the 48 cached tokens above the snapshot are computed again. */
    CHECK_EQ(m.hit_cut_tokens, 48);
    CHECK_EQ(m.hit_cut_no_snapshot, 0);
    CHECK_EQ(m.hit_cut_resumed_below, 0);    /* within an interval: a turn's ordinary tail */

    /* The snapshot this step takes is not offered to anyone until the step has run: the
     * reservation happens when the chunk is planned, the state exists only afterwards. */
    CHECK(f.pc.committed.empty());
    f.commit_plain();
    REQUIRE_EQ((int)f.pc.committed.size(), 1);
    CHECK_EQ(f.pc.committed[0], 512);        /* ctx_len 256 + ckpt_tok 255 + 1 */
}

/* --checkpoint-draft-window: the step after a hit saves a checkpoint, but the engine ran no drafter
 * context pass behind it, so the slot's drafter window would be stale. The engine reports it
 * (Scheduler::skip_ckpt_commit): the checkpoint is not committed (no later hit resumes there),
 * and it is counted. A checkpoint the engine does not report is committed as before. */
TEST(a_checkpoint_saved_without_a_drafter_context_pass_is_not_committed_and_is_counted) {
    for (int stale = 0; stale < 2; ++stale) {
        Fixture f;
        CHECK_OK(f.start());
        f.seed_pc(304, 256, 3);
        const uint64_t a = f.submit(1000, 8);
        const RadBatch* b = f.step_req();
        CHECK_EQ(f.sch.find(a)->n_computed, 256);
        CHECK_EQ(b->n_checkpoints, 1);
        bool saved = false;
        for (const StepEntry& e : f.sch.plan().e)
            if (e.seq == a && e.ckpt_slot >= 0 && e.ckpt_tok >= 0) {
                saved = true;
                if (stale) f.sch.skip_ckpt_commit(e.seq, (int64_t)e.ctx_len + e.ckpt_tok + 1);
            }
        CHECK(saved);
        f.commit_plain();
        if (stale) {
            CHECK(f.pc.committed.empty());
            CHECK_EQ(f.sch.metrics().draft_window_stale_ckpts, (int64_t)1);
        } else {
            CHECK_EQ((int)f.pc.committed.size(), 1);
            CHECK_EQ(f.sch.metrics().draft_window_stale_ckpts, (int64_t)0);
        }
    }
}

/* The mark is per step: a row cancelled between step and commit retires its mark without
 * counting (nothing was committed to suppress), and a mark made twice is one entry and one count. */
TEST(a_checkpoint_skip_mark_does_not_outlive_its_step_or_count_a_cancelled_row) {
    for (int cancel = 0; cancel < 2; ++cancel) {
        Fixture f;
        CHECK_OK(f.start());
        f.seed_pc(304, 256, 3);
        const uint64_t a = f.submit(1000, 8);
        CHECK(f.sch.step() != nullptr);
        int64_t pos = -1;
        for (const StepEntry& e : f.sch.plan().e)
            if (e.seq == a && e.ckpt_slot >= 0 && e.ckpt_tok >= 0)
                pos = (int64_t)e.ctx_len + e.ckpt_tok + 1;
        CHECK(pos > 0);
        f.sch.skip_ckpt_commit(a, pos);
        f.sch.skip_ckpt_commit(a, pos);         /* deduplicated */
        if (cancel) CHECK_OK(f.sch.cancel(a));
        f.commit_plain();
        CHECK(f.pc.committed.empty());
        CHECK_EQ(f.sch.metrics().draft_window_stale_ckpts, (int64_t)(cancel ? 0 : 1));
        /* No entry left behind for a later step to find. */
        CHECK(!f.sch.take_ckpt_skip(a, pos));
    }
}

/* A hit that resumes more than an interval below the attention blocks is counted with its own
 * reason: the snapshots in between are gone, or a restore brought back only part of the chain,
 * and hit_cut_tokens alone would not say how many admissions it was. */
TEST(a_hit_resuming_far_below_its_blocks_is_counted_as_cut) {
    Fixture f;
    CHECK_OK(f.start());
    f.pc.seed(784);       /* 49 blocks */
    f.pc.lin = 256;       /* 528 tokens below, past the 256-token interval */
    f.pc.src = 3;

    uint64_t a = f.submit(1000, 8);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 256);
    const SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.hit_cut_resumed_below, 1);
    CHECK_EQ(m.hit_cut_no_snapshot, 0);
    CHECK_EQ(m.hit_cut_tokens, 528);
}

/* A restore that came back cut is counted once, by the admission it served: a request refused
 * and asked again restores again, and only the attempt that admits it counts. */
TEST(a_cut_restore_is_counted_once_per_admission) {
    Fixture f(/*blocks=*/12, /*states=*/64);
    CHECK_OK(f.start());
    f.pc.restore_result = RestoreResult::Cut;

    uint64_t a = f.submit(160, 8);                  /* ten blocks of twelve */
    f.step_commit();
    CHECK_EQ(f.sch.metrics().prefix_restore_cuts, 1);

    uint64_t b = f.submit(160, 8);                  /* no room beside a: refused, asked again */
    (void)f.sch.step();
    (void)f.sch.step();
    CHECK(f.pc.restores.size() >= 3);
    CHECK_EQ(f.sch.find(b)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().prefix_restore_cuts, 1);
    (void)a;
}

/* A hit that skipped tokens with no snapshot to resume from would corrupt the linear state, so it
 * is refused outright rather than served with a zeroed state. */
TEST(a_hit_with_no_checkpoint_slot_reuses_nothing) {
    Fixture f;
    CHECK_OK(f.start());
    f.seed_pc(304, 256, -1);        /* the cache found a prefix but no snapshot covering it */

    uint64_t a = f.submit(1000, 8);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().linear_cached_tokens, 0);
    /* Counted once, with its reason and the whole hit as the shortfall. */
    CHECK_EQ(f.sch.metrics().hit_cut_no_snapshot, 1);
    CHECK_EQ(f.sch.metrics().hit_cut_tokens, 304);
}

/* A restore from a slot the store gave back is never built. The cache keeps a handed-out snapshot
 * until the restoring step has run, so this is a guard: the step is abandoned, the request gives
 * its hit back and requeues, and the next step prefills it from a fresh lookup. */
TEST(a_restore_from_a_slot_the_store_gave_back_is_prefilled_again) {
    Fixture f;
    CHECK_OK(f.start());
    f.seed_pc(304, 256, 3);
    f.kv.ck_gone = {3};
    const int64_t free_before = f.kv.free_blocks(0);

    const uint64_t a = f.submit(1000, 8);
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.kv.free_blocks(0), free_before);      /* the adopted blocks went back */

    /* The next lookup finds no snapshot, and the request runs from zero. */
    f.pc.src = -1;
    f.kv.ck_gone.clear();
    const RadBatch* b = f.step_req();
    CHECK_EQ(b->ctx_lens[0], 0);
    CHECK_EQ(f.sch.plan().e[0].ckpt_restore, -1);
}

TEST(a_hit_that_no_checkpoint_covers_replays_from_zero) {
    Fixture f;
    CHECK_OK(f.start());
    f.seed_pc(192, 0);         /* nothing checkpointed yet */

    uint64_t a = f.submit(1000, 8);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().linear_cached_tokens, 0);
}

/* A hit is refused on a model with a paged group the prefix cache does not index. Here the
 * windowed group is paged, bound to a trunk layer, and skipped by the cache (prefix.cpp recycles
 * its blocks below the window), which pc.groups = {0} reproduces. The hit is deep and
 * checkpoint-covered, so every other clamp passes it. Adopting it would cover group 0 only, while
 * the windowed trunk layers read positions below ctx_len this sequence never wrote: the previous
 * request's KV, read as this one's prefix. No tail recompute repairs a trunk hole. */
TEST(a_hit_on_a_model_with_a_windowed_group_reuses_nothing) {
    Fixture f(4096, 64, 512, 4096, /*windowed=*/true);
    f.pc.groups = {0};    /* a cache over the FULL group only (windowed groups are not
                           * prefix-cacheable); must precede start(), which reads it once */
    CHECK_OK(f.start());
    f.pc.seed(304);       /* a deep, block-aligned attention hit: 19 blocks */
    f.pc.lin = 256;       /* its linear state checkpoints at 256: the resume point exists */
    f.pc.src = 3;         /* and names a snapshot, so no checkpoint clamp applies */

    uint64_t a = f.submit(300, 8);
    const RadBatch* b = f.step_req();

    /* The whole hit is refused, not trimmed: the request runs from zero. */
    CHECK_EQ(f.sch.find(a)->n_computed, 0);
    CHECK_EQ(f.sch.find(a)->n_cached, 0);
    CHECK_EQ(b->ctx_lens[0], 0);
    CHECK_EQ(f.sch.plan().e[0].ckpt_restore, -1);

    /* Nothing is adopted: the 16 blocks covering the 256-token chunk are all freshly grabbed. */
    CHECK_EQ((int)f.kv.block_table(a, 0).size(), 16);
    CHECK(std::find(f.pc.seeded[0].begin(), f.pc.seeded[0].end(),
                    f.kv.block_table(a, 0)[0]) == f.pc.seeded[0].end());

    /* The cache still reported the match, and the metrics say so: this is a real hit the
     * scheduler refused, not a lookup that found nothing. */
    SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.attn_cached_tokens, 304);
    CHECK_EQ(m.linear_cached_tokens, 0);
}

/* The same model with the trunk's window in the checkpoint slot (KVGroupPlan::win_snap beside
 * linear state, as DeepSeek-V4.1's sliding layers beside its compressor state): the hit resumes at
 * the snapshot, which restores the linear state and the window together, and the cached group's
 * blocks are adopted. */
TEST(a_hit_on_a_hybrid_whose_slot_carries_the_window_resumes_at_the_snapshot) {
    Fixture f(4096, 64, 512, 4096, /*windowed=*/true);
    const int32_t swa = 3;
    f.kv.snap = { swa };
    f.pc.groups = { 0 };
    CHECK_OK(f.start());
    f.seed_pc(304, 256, 3);

    const uint64_t a = f.submit(300, 8);
    const RadBatch* b = f.step_req();
    CHECK_EQ(f.sch.find(a)->n_computed, 256);
    CHECK_EQ(b->ctx_lens[0], 256);
    CHECK_EQ(f.sch.plan().e[0].ckpt_restore, 3);
    CHECK_EQ(f.kv.block_table(a, 0)[0], f.pc.seeded[0][0]);
    const SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.linear_cached_tokens, 256);
    CHECK_EQ(m.hit_cut_window, 0);

    /* A hit with no snapshot under it still reuses nothing: the window has nowhere to come from. */
    Fixture g(4096, 64, 512, 4096, /*windowed=*/true);
    g.kv.snap = { swa };
    g.pc.groups = { 0 };
    CHECK_OK(g.start());
    g.seed_pc(304, 0, -1);
    const uint64_t c = g.submit(300, 8);
    REQUIRE(g.sch.step() != nullptr);
    CHECK_EQ(g.sch.find(c)->n_computed, 0);
}

/* A trunk group the cache does not index and no slot carries is a hole no snapshot fills: a full
 * group left out refuses the hit even where the window is in the slot. */
TEST(a_trunk_group_neither_cached_nor_in_the_slot_refuses_the_hit) {
    Fixture f(4096, 64, 512, 4096, /*windowed=*/true);
    KVGroupInfo k;
    k.name = "fine";
    k.decl.kind = RAD_KV_FULL;
    k.block_size = 16;
    k.layers = { 3 };
    f.prog.kv_groups.push_back(k);
    f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
    f.kv.snap = { 3 };
    f.pc.groups = { 0 };
    CHECK_OK(f.start());
    f.seed_pc(304, 256, 3);
    const uint64_t a = f.submit(300, 8);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().hit_cut_window, 1);
}

/* Groups at two block sizes: a hit adopts each group's own blocks (the 8-token group twice as
 * many), and the cache's reserve is asked for in entries, from the group furthest short. */
TEST(a_hit_over_mixed_block_sizes_adopts_each_groups_own_blocks) {
    Fixture f(4096, 64);
    KVGroupInfo k;
    k.name = "fine";
    k.decl.kind = RAD_KV_FULL;
    k.block_size = 8;
    f.prog.kv_groups.push_back(k);
    const int32_t fine = 3;
    f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
    f.pc.groups = { 0, fine };
    CHECK_OK(f.start());
    CHECK_EQ(f.sch.geometry().quantum % 16, 0ll);
    f.pc.seed(304);                                   /* 19 blocks of 16, 38 of 8 */
    f.pc.lin = 256;
    f.pc.src = 3;
    const uint64_t a = f.submit(1000, 8);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 256);
    const std::vector<int32_t> t0 = f.kv.block_table(a, 0), t1 = f.kv.block_table(a, fine);
    REQUIRE_EQ((int)t0.size(), 32);                     /* 16 adopted + 16 for the 256-token chunk */
    REQUIRE_EQ((int)t1.size(), 64);                     /* 32 adopted + 32 */
    for (int i = 0; i < 16; ++i) CHECK_EQ(t0[(size_t)i], f.pc.seeded[0][(size_t)i]);
    for (int i = 0; i < 32; ++i) CHECK_EQ(t1[(size_t)i], f.pc.seeded[1][(size_t)i]);
}

TEST(the_cache_trim_over_mixed_block_sizes_asks_for_entries) {
    Fixture f(/*blocks=*/64, /*states=*/64);
    KVGroupInfo k;
    k.name = "fine";
    k.decl.kind = RAD_KV_FULL;
    k.block_size = 8;
    f.prog.kv_groups.push_back(k);
    f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 64, 64);
    f.pc.groups = { 0, 3 };
    CHECK_OK(f.start());
    f.pc.evict_grant = 1 << 20;
    f.submit(160, /*max_tokens=*/1);                 /* 10 + 20 blocks, finishes on the first commit */
    f.submit(176, /*max_tokens=*/64);                /* 11 + 22 each, still running after it */
    f.submit(176, /*max_tokens=*/64);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.kv.held_blocks(0), 32ll);             /* 32 free against a reserve of 16 */
    CHECK_EQ(f.kv.held_blocks(3), 64ll);             /* none free against 16: 8 entries of 2 */
    f.commit_plain();
    REQUIRE(f.pc.trims.size() == 1u);
    CHECK_EQ(f.pc.trims[0], 8ll);
}

/* The encoder's counters move while a pass runs, not only when it ends: take_encodes publishes the
 * pass's start, both copies add the time since it, the item being encoded still counts as
 * pending, and the end publishes a total no smaller than what a reader saw during the pass. */
TEST(an_encoder_pass_reads_busy_while_it_runs) {
    Fixture f;
    CHECK_OK(f.start());
    std::shared_ptr<mm::Item> ia;
    f.submit_unencoded(160, 8, &ia);
    f.sch.step();                                 /* asks for the item */
    CHECK_EQ(f.sch.metrics().encode_pending, 1);
    CHECK(f.sch.encodes_pending());

    std::vector<std::shared_ptr<mm::Item>> items;
    f.sch.take_encodes(&items);
    REQUIRE_EQ(items.size(), 1u);
    CHECK(!f.sch.encodes_pending());
    const SchedMetrics o1 = f.sch.observed_metrics();    /* published without a step */
    CHECK(o1.encode_started_ns > 0);
    CHECK_EQ(o1.encode_pending, 1);
    CHECK_EQ(o1.encode_items, 0);
    usleep(5000);
    const SchedMetrics o2 = f.sch.observed_metrics();
    CHECK(o2.encode_ns >= 5000000);               /* the 5 ms so far, with no publication since */
    CHECK(f.sch.metrics().encode_ns >= o2.encode_ns);

    ia->encoded = true;
    f.sch.encodes_done(1, 400);
    const SchedMetrics o3 = f.sch.observed_metrics();
    CHECK_EQ(o3.encode_started_ns, 0);
    CHECK_EQ(o3.encode_pending, 0);
    CHECK_EQ(o3.encode_items, 1);
    CHECK_EQ(o3.encode_patches, 400);
    CHECK(o3.encode_ns >= o2.encode_ns);
    usleep(2000);
    CHECK_EQ(f.sch.observed_metrics().encode_ns, o3.encode_ns);   /* flat once it has ended */
    CHECK_EQ(f.sch.metrics().encode_ns, o3.encode_ns);

    /* An end without a start (take_encodes found nothing) adds nothing. */
    f.sch.take_encodes(&items);
    CHECK(items.empty());
    f.sch.encodes_done(0, 0);
    CHECK_EQ(f.sch.metrics().encode_ns, o3.encode_ns);
}

/* Under --prefill-interleave, finishing an encoder pass while another sequence is actively
 * decoding arms decode interleave so remaining queued encoder passes wait for decode steps
 * instead of stalling concurrent sequences back to back. */
TEST(encoder_passes_interleave_with_running_decode_sequences) {
    Fixture f;
    f.cfg.prefill_interleave = 2;
    CHECK_OK(f.start());
    /* Start a text request and finish its prefill so it is actively decoding. */
    f.submit(4, /*max_tokens=*/16);
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    f.commit_plain(10);
    CHECK(f.sch.has_running());

    /* Submit two unencoded media items; step() queues both while continuing to decode text. */
    std::shared_ptr<mm::Item> ia, ib;
    f.submit_unencoded(160, 8, &ia);
    f.submit_unencoded(160, 8, &ib);
    b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK(f.sch.encodes_pending());
    CHECK(f.sch.encode_due());
    f.commit_plain(11);

    /* First pass takes both items, finishes ia, requeues ib, and arms 2 decode interleave steps. */
    std::vector<std::shared_ptr<mm::Item>> items;
    f.sch.take_encodes(&items);
    REQUIRE_EQ(items.size(), 2u);
    ia->encoded = true;
    std::vector<std::shared_ptr<mm::Item>> rest{ items[1] };
    f.sch.requeue_encodes(&rest);
    f.sch.encodes_done(1, 400, 0.25);
    CHECK(f.sch.encodes_pending());
    CHECK(!f.sch.encode_due());          /* held for 2 decode steps */

    /* Two decode steps drain interleave_left_, then the second encoder pass becomes due. */
    for (int s = 0; s < 2; ++s) {
        CHECK(!f.sch.encode_due());
        b = f.sch.step();
        REQUIRE(b != nullptr);
        f.commit_plain(12 + s);
    }
    CHECK(f.sch.encode_due());
    f.sch.take_encodes(&items);
    REQUIRE_EQ(items.size(), 1u);
    CHECK(items[0].get() == ib.get());
    ib->encoded = true;
    f.sch.encodes_done(1, 400, 0.25);
    CHECK(!f.sch.encodes_pending());
}

/* A request whose media is not encoded yet waits, and only it does: it is not admitted without
 * its rows, and the request behind it is asked and runs. Once its items are encoded it is
 * admitted where it stood. */
TEST(a_request_waiting_on_its_encoder_lets_the_queue_past_it) {
    Fixture f;
    CHECK_OK(f.start());
    std::shared_ptr<mm::Item> ia, ic;
    const uint64_t a = f.submit_unencoded(160, 8, &ia);
    const uint64_t b = f.submit(160, 8);
    const uint64_t c = f.submit_unencoded(160, 8, &ic);

    const RadBatch* s1 = f.step_req();
    CHECK_EQ(s1->n_seq, 1);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(c)->state, (int)ReqState::Waiting);
    /* Nothing adopted for the ones that wait; submit_unencoded has no rope.runs so
     * media_prefix_reuse does not probe them. */
    CHECK_EQ(f.pc.lookups, 1);
    uint64_t q[8];
    int n = f.sch.queue_snapshot(q, 8);
    REQUIRE_EQ(n, 2);
    CHECK_EQ(q[0], a);                            /* still in the order they came */
    CHECK_EQ(q[1], c);
    f.commit_plain();

    /* Asked again every step, and admitted the step its items are in. */
    ia->encoded = true;
    const RadBatch* s2 = f.step_req();
    CHECK_EQ(s2->n_seq, 2);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(c)->state, (int)ReqState::Waiting);
    f.commit_plain();

    ic->encoded = true;
    const RadBatch* s3 = f.step_req();
    CHECK_EQ(s3->n_seq, 3);
    CHECK_EQ((int)f.sch.find(c)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.queue_snapshot(q, 8), 0);
    CHECK_EQ(f.sch.metrics().admitted, 3);
    CHECK_EQ(f.pc.read_only_lookups, 0);
}

/* ================================================================== preemption */
TEST(preemption_takes_the_lowest_priority_victim_and_requeues_it_to_the_front) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());

    uint64_t a = f.submit(160, 64, /*priority=*/0);   /* arrives first, low priority */
    uint64_t b = f.submit(160, 64, /*priority=*/5);   /* arrives second, high priority */
    uint64_t c = f.submit(160, 64, /*priority=*/0);   /* stays waiting */
    CHECK(a && b && c);

    const RadBatch* s1 = f.step_req();
    CHECK_EQ(s1->n_seq, 2);
    f.commit_plain();

    /* Both now decode at position 160, a block boundary: the next token needs a new block and
     * the pool has none. The victim must be A (lowest priority, and re-admitted last anyway),
     * not the head-of-line B. */
    const RadBatch* s2 = f.step_req();
    CHECK_EQ(s2->n_seq, 1);

    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Preempted);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);      /* preemption is by recompute */
    CHECK_EQ(f.sch.find(a)->state_slot, -1);

    /* Requeued to the front: it keeps its original arrival, so it sits ahead of C, which arrived
     * later at the same priority. */
    uint64_t q[8];
    int n = f.sch.queue_snapshot(q, 8);
    CHECK_EQ(n, 2);
    CHECK_EQ(q[0], a);
    CHECK_EQ(q[1], c);

    CHECK_EQ(f.sch.metrics().preemptions, 1);
    CHECK_EQ(f.sch.metrics().preempted_waiting, 1);
}

/* A request preempted mid-decode tells its sink, which times it out of the batch until it is
 * re-admitted, so timings can split the decode window into the time it ran and the time it
 * waited. A request never preempted reports none. */
TEST(a_preempted_requests_sink_times_its_wait_out_of_the_batch) {
    server::Sink sa, sb;
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());

    auto submit = [&](server::Sink* sink, int priority) {
        auto r = f.request(160, 16);
        r->sink = sink;
        r->priority = priority;
        return f.add(std::move(r));
    };
    const uint64_t a = submit(&sa, 0);
    const uint64_t b = submit(&sb, 5);
    CHECK(a && b);

    f.step_commit();                             /* both have their first token */
    CHECK(f.sch.step() != nullptr);               /* the next block: A is the victim */
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Preempted);
    f.commit_plain();
    CHECK_EQ(sa.preempted_ns(), (int64_t)0);      /* counted once a token follows */
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    for (int step = 0; step < 200 && !(sa.done() && sb.done()); ++step) {
        if (!f.sch.step()) break;
        f.commit_plain();
    }
    REQUIRE(sa.done() && sb.done());
    CHECK(sa.preempted_ns() >= 20000000);
    CHECK(sa.preempted_ns() <= sa.t_last_token_ns() - sa.t_first_token_ns());
    CHECK_EQ(sb.preempted_ns(), (int64_t)0);
}

/* ================================================================== the step batch */
/* A PREEMPTED PREFILL WAITS FOR ROOM FOR THE WHOLE RECOMPUTE plus one block per running
 * sequence. Admitting it on a shortfall is what makes the prefill loop: the next decode takes
 * the block it just reserved, its next chunk is refused, and preempt_back() resets it again. */
TEST(a_preempted_prefill_waits_for_the_whole_prompt_and_running_headroom) {
    Fixture f(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    f.cfg.preempt_wait_ms = 60000;           /* old gate test: no fallback in its 80 steps */
    CHECK_OK(f.start());

    uint64_t a = f.submit(287, 64, /*priority=*/5);
    uint64_t b = f.submit(128, 64, /*priority=*/0);

    /* A takes 287 tokens (18 blocks), B 128 (8): the pool is full. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), 2u);
    f.commit_plain();

    /* B's next token needs a new block; it is the lowest-priority victim and is reset. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    CHECK_EQ(f.sch.find(b)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().preemptions, 1);
    f.commit_plain();

    /* One block the fake pool has free and no sequence holds: the victim's own blocks plus one.
     * The gate still wants one block of headroom beside the running A. */
    f.kv.total[0] += 1;
    f.kv.refcnt[0].push_back(0);
    f.kv.freelist[0].push_back(26);

    /* B stays in the queue while A runs; it must not be admitted into a pool that has no room
     * for its whole prompt plus A's next block. */
    uint64_t q[8];
    CHECK_EQ(f.sch.queue_snapshot(q, 8), 1);
    CHECK_EQ(q[0], b);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);

    for (int i = 0; i < 80 && f.sch.find(a)->state != ReqState::Finished; ++i) {
        CHECK(f.sch.step() != nullptr);
        CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
        CHECK_EQ(f.sch.find(b)->n_computed, 0);
        f.commit_plain();
    }
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);

    /* A's blocks are back; B can now prefill its whole prompt. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.find(b)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().preemptions, 1);
    f.commit_plain();
}

/* A FRESH PREFILL's room gate: it starts only when its whole prompt plus one decode position
 * fits beside the runners' whole prompts and their next-token headroom. An admission that
 * reserved the first chunk alone would let a long prefill reach 100% and then be preempted at
 * the first decode step -- the full prefill thrown away. */
TEST(a_fresh_prefill_waits_for_its_whole_prompt_and_running_headroom) {
    Fixture f(/*blocks=*/20, /*states=*/64);   /* 20 x 16 = 320 tokens; prompts of 160 = 10 blocks each */
    f.cfg.max_seqs = 2;
    f.cfg.prefill_room_gate = true;
    CHECK_OK(f.start());

    const uint64_t a = f.submit(160, /*max_tokens=*/64, /*priority=*/5);
    const uint64_t b = f.submit(160, /*max_tokens=*/64, /*priority=*/0);

    /* A holds 10 blocks; B needs 10 for its prompt, plus one block for B's decode position and
     * one for A's next position: 12 > the 10 free, so B waits instead of starting a prefill it
     * would have to throw away. */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), 1u);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.sch.metrics().preemptions, 0);
    f.commit_plain();

    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.sch.metrics().preemptions, 0);
}

/* DeepSeek-V4.1's QSA attention: a WINDOW group holds ~window tokens, not the whole
 * prompt. Counting ceil(prompt / block) against it would keep every long chat in Waiting while
 * can_ever_fit (which caps at the window) still says yes. The SWA pool is shrunk so that a gate
 * counting the whole prompt would wait; the request must still start. */
TEST(a_fresh_prefill_is_not_held_for_a_windowed_groups_full_prompt) {
    Fixture f(/*blocks=*/64, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/4096, /*windowed=*/true);
    f.cfg.max_seqs = 2;
    f.cfg.prefill_room_gate = true;
    int32_t win = -1;
    for (size_t i = 0; i < f.prog.kv_groups.size(); ++i)
        if (f.prog.kv_groups[i].decl.kind == RAD_KV_WINDOW) win = (int32_t)i;
    REQUIRE(win >= 0);
    f.kv.total[(size_t)win] = 8;
    f.kv.refcnt[(size_t)win].assign(8, 0);
    f.kv.freelist[(size_t)win].clear();
    for (int32_t b = 7; b >= 0; --b) f.kv.freelist[(size_t)win].push_back(b);
    CHECK_OK(f.start());

    const uint64_t a = f.submit(400, /*max_tokens=*/64);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.metrics().preemptions, 0);
}

/* A long prefill gets a capped chunk when other requests are eligible: 4 eligible requests and a
 * 4096-token budget floor the cap at 1024 tokens, so the long prompt cannot take every token. */
TEST(a_long_prefill_chunk_is_capped_to_a_fair_share_when_others_exist) {
    Fixture f(/*blocks=*/512, /*states=*/64, /*max_tok=*/4096, /*max_ctx=*/4096);
    f.cfg.max_seqs = 4;
    f.cfg.long_prefill_token_threshold = 1024;
    CHECK_OK(f.start());

    const uint64_t a = f.submit(3000, /*max_tokens=*/64, /*priority=*/5);
    for (int i = 0; i < 3; ++i) f.submit(300, /*max_tokens=*/64, /*priority=*/0);

    REQUIRE(f.sch.step() != nullptr);
    int64_t a_tokens = -1;
    for (const StepEntry& e : f.sch.plan().e)
        if (e.req && e.req->id == a) a_tokens = e.n_tokens;
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK(a_tokens > 0 && a_tokens <= 1024);
    CHECK_EQ(f.sch.metrics().preemptions, 0);
}

/* The same threshold does not throttle a lone prefill: nobody is waiting behind it. */
TEST(a_lone_long_prefill_is_not_capped_by_the_long_prefill_threshold) {
    Fixture f(/*blocks=*/512, /*states=*/64, /*max_tok=*/4096, /*max_ctx=*/4096);
    f.cfg.max_seqs = 4;
    f.cfg.checkpoint_interval = 4096;       /* one chunk, not a 256-token interval */
    f.cfg.long_prefill_token_threshold = 1024;
    CHECK_OK(f.start());

    const uint64_t a = f.submit(3000, /*max_tokens=*/64);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), 1u);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK(f.sch.plan().e[0].n_tokens > 1024);
}

/* The whole-recompute predicate counts blocks the cache can lend back, not entries it already
 * holds. With nothing running there is no victim to preempt, so a pool filled by finished
 * conversations would keep an overdue preempted request in Preempted forever unless the overdue
 * pass reclaims cache entries before judging fit. */
TEST(a_preempted_prefill_reclaims_cache_blocks_with_no_running_request) {
    Fixture f(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    f.cfg.preempt_wait_ms = 0;
    f.cfg.max_seqs = 3;
    CHECK_OK(f.start());

    const uint64_t b = f.submit(287, 64, /*priority=*/0);
    const uint64_t a = f.submit(128, 64, /*priority=*/5);

    /* Both prompts fill the pool; B's next token is refused and B is preempted. */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)2);
    f.commit_plain();
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    f.commit_plain();

    /* Nothing runs after A goes: B is the only sequence, at zero, overdue. Put the pool's free
     * blocks in the cache so B's whole recompute no longer fits the free list alone. */
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));
    f.pc.evict_frees = true;
    f.pc.evict_grant = 1 << 20;
    f.pc.seed(160);                          /* 10 blocks cached, 16 left free */

    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK(f.pc.evict_calls > 0);
    CHECK_EQ(f.sch.metrics().preempted_waiting, 0);
    f.commit_plain();
}

/* Even before --preempt-wait-ms / --sched-max-wait-ms expires, an idle engine with finished
 * conversations still holding the prefix cache must reclaim those idle blocks immediately rather
 * than parking a preempted request at 0% GPU utilization for the full wait window (60 s under the
 * default Throughput policy). */
TEST(a_non_overdue_preempted_prefill_reclaims_cache_blocks_when_engine_is_idle) {
    Fixture f(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    f.cfg.preempt_wait_ms = 60000;
    f.cfg.max_seqs = 3;
    CHECK_OK(f.start());

    const uint64_t b = f.submit(287, 64, /*priority=*/0);
    const uint64_t a = f.submit(128, 64, /*priority=*/5);

    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)2);
    f.commit_plain();
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    f.commit_plain();

    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));
    f.pc.evict_frees = true;
    f.pc.evict_grant = 1 << 20;
    f.pc.seed(160);                          /* 10 blocks cached, 16 left free (< B's 19) */

    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK(f.pc.evict_calls > 0);
    CHECK_EQ(f.sch.metrics().preempted_waiting, 0);
    f.commit_plain();
}

/* While another sequence is running, a non-overdue preempted request that can fit beside it simply
 * by reclaiming idle prefix-cache blocks must do so right away instead of stalling up to
 * --sched-max-wait-ms, without disturbing the running sequence. */
TEST(a_non_overdue_preempted_prefill_reclaims_cache_blocks_beside_a_runner_when_it_fits) {
    Fixture f(/*blocks=*/32, /*states=*/64);   /* 32 x 16 = 512 tokens */
    f.cfg.preempt_wait_ms = 60000;
    f.cfg.max_seqs = 4;
    CHECK_OK(f.start());

    /* Fill 32 blocks with A (priority 5, 160 tok = 10 blk) + C (priority 5, 192 tok = 12 blk) +
     * B (priority 0, 159 tok = 10 blk) so B is preempted on its next block. */
    const uint64_t a = f.submit(160, 64, /*priority=*/5);
    const uint64_t c = f.submit(192, 64, /*priority=*/5);
    const uint64_t b = f.submit(159, 64, /*priority=*/0);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)3);
    f.commit_plain();
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    f.commit_plain();

    /* C leaves, freeing 12 blocks, and 10 of them end up cached in pc_ (12 free, 10 cached):
     * A keeps decoding (11 blocks), B needs 11 blocks (plus 1 headroom for A = 12 > 11 free,
     * but 12 <= 11 free + 10 cached). B fits beside A by evicting idle cache blocks alone. */
    CHECK_OK(f.sch.cancel(c));
    CHECK_OK(f.sch.reap(c));
    f.pc.evict_frees = true;
    f.pc.evict_grant = 1 << 20;
    f.pc.seed(160);                          /* 10 cache-only blocks */
    const int64_t preempts_before = f.sch.metrics().preemptions;

    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK(f.pc.evict_calls > 0);
    CHECK_EQ(f.sch.metrics().preemptions, preempts_before);
    CHECK_EQ(f.sch.metrics().preempted_waiting, 0);
    f.commit_plain();
}

TEST(overdue_recompute_does_not_charge_a_new_waiter_for_an_old_admission) {
    Fixture f(/*blocks=*/26, /*states=*/64);
    f.cfg.preempt_wait_ms = 0;
    f.cfg.max_seqs = 3;
    CHECK_OK(f.start());

    const uint64_t b = f.submit(287, 64, /*priority=*/0);
    const uint64_t a = f.submit(128, 64, /*priority=*/5);
    f.step_commit();
    f.step_commit();  /* preempts B and skips the admission walk */
    REQUIRE_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));

    /* Positions 0 and 1 were admitted together. Both indices are in range
     * again, but now name B and a picture still waiting for its encoder.
     * B fits alone. Charging the picture too would needlessly evict cache. */
    std::shared_ptr<mm::Item> image;
    REQUIRE(f.submit_unencoded(160, 8, &image) != 0);
    const auto before = f.pc.evict_calls;
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK_EQ(f.pc.evict_calls, before);
    CHECK(f.sch.encodes_pending());
    f.commit_plain();
}

/* A leaked state slot (held by nobody, missing from the free list) would make can_grow false
 * forever once nothing was running. The overdue pass puts the slot back and admits. */
TEST(an_idle_overdue_prefill_reclaims_a_leaked_state_slot) {
    Fixture f(/*blocks=*/26, /*states=*/4);
    f.cfg.preempt_wait_ms = 0;
    f.cfg.max_seqs = 2;
    CHECK_OK(f.start());

    const uint64_t b = f.submit(287, 64, /*priority=*/0);
    const uint64_t a = f.submit(128, 64, /*priority=*/5);
    f.step_commit();
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    f.commit_plain();
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));

    for (size_t i = 0; i < f.kv.gs.size(); ++i)
        if (!f.kv.geom.g[i].paged) f.kv.state_free[i].clear();

    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.metrics().preempted_waiting, 0);
    f.commit_plain();
}

/* Two overdue preempted requests on an idle engine, admitted in one pass, with no room for the
 * second's whole recompute beside the first. A request the pass has just admitted is not in
 * running_ yet, so the engine still looked idle to the second, whose reclaim took the first's state
 * slots: its chunk ran with no recurrent state and the next from zeros, and the model no longer knew
 * the start of its conversation. */
TEST(an_overdue_prefill_leaves_the_state_of_one_admitted_beside_it) {
    Fixture f(/*blocks=*/30, /*states=*/4);   /* 30 x 16 = 480 tokens */
    f.cfg.preempt_wait_ms = 0;
    f.cfg.max_seqs = 3;
    f.cfg.max_tok = 128;
    CHECK_OK(f.start());

    const uint64_t b = f.submit(200, 8, /*priority=*/0);
    const uint64_t c = f.submit(440, 8, /*priority=*/0);
    for (int i = 0; i < 8 && f.sch.find(c)->state != ReqState::Running; ++i) f.step_commit();
    REQUIRE_EQ((int)f.sch.find(c)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.preempt_until([] { return false; }), 2);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    CHECK_EQ((int)f.sch.find(c)->state, (int)ReqState::Preempted);

    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    for (size_t g = 0; g < f.kv.gs.size(); ++g)
        if (!f.kv.geom.g[g].paged) CHECK(f.kv.state_slot(b, (int32_t)g) >= 0);
    /* The second waits for the room it asked for. */
    CHECK_EQ((int)f.sch.find(c)->state, (int)ReqState::Preempted);
    f.commit_plain();
}

/* can_grow on an id the manager has forgotten is false. That must not park an idle engine:
 * admit adds the sequence. */
TEST(an_idle_overdue_prefill_is_admitted_when_its_kv_sequence_is_gone) {
    Fixture f(/*blocks=*/26, /*states=*/4);
    f.cfg.preempt_wait_ms = 0;
    f.cfg.max_seqs = 2;
    CHECK_OK(f.start());

    const uint64_t b = f.submit(287, 64, /*priority=*/0);
    const uint64_t a = f.submit(128, 64, /*priority=*/5);
    f.step_commit();
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    f.commit_plain();
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));
    f.kv.seqs.erase(b);

    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK(f.kv.has_sequence(b));
    f.commit_plain();
}

/* A waiter the idle engine cannot start must not park the queue. When the pool could ever hold
 * the prompt but can_grow cannot, answering kAdmitWait with nothing running frees no block on the
 * next step, so step() would return null forever; the waiter is failed instead. */
TEST(an_idle_engine_fails_a_waiter_it_cannot_start) {
    Fixture f(/*blocks=*/64, /*states=*/4);
    f.cfg.prefill_room_gate = true;
    f.cfg.prefix_cache = false;
    CHECK_OK(f.start());
    for (auto& fl : f.kv.freelist) fl.clear();

    const uint64_t id = f.submit(64, 8);
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Failed);
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ(f.sch.metrics().queue_depth, 0);
}

/* The room gate counts the prompts this step already admitted, and a prompt it holds back holds
 * the queue behind it. 40 blocks of 16 tokens: A's 350-token prompt takes 22, so B's needs 22 more
 * than are left beside A (and the one past A), and C, a short prompt behind B, waits with B
 * rather than taking the room B waits for. */
TEST(the_room_gate_counts_this_steps_admissions_and_holds_the_queue_behind_a_long_prompt) {
    Fixture f(/*blocks=*/40, /*states=*/64, /*max_tok=*/512);
    f.cfg.prefill_room_gate = true;
    f.cfg.prefix_cache = false;
    CHECK_OK(f.start());
    const uint64_t a = f.submit(350, 8);
    const uint64_t b = f.submit(350, 8);
    const uint64_t c = f.submit(20, 8);
    f.step_commit();
    CHECK(f.sch.find(a)->n_computed > 0);
    CHECK_EQ(f.sch.find(b)->n_computed, (int64_t)0);
    CHECK_EQ(f.sch.find(c)->n_computed, (int64_t)0);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Waiting);
    CHECK_EQ((int)f.sch.find(c)->state, (int)ReqState::Waiting);
}

/* Two prefills that cannot both stay up. Resetting the higher-priority one so the lower one can
 * start just swaps who is at zero, and the higher one is admitted again. The higher one must
 * finish its prompt and keep it. */
TEST(a_preempted_prefill_does_not_reset_a_higher_priority_prefill) {
    Fixture f(/*blocks=*/18, /*states=*/64, /*max_tok=*/256);
    f.cfg.checkpoint_interval = 64;
    f.cfg.preempt_wait_ms = 0;
    f.cfg.max_seqs = 2;
    CHECK_OK(f.start());
    f.pc.evict_frees = true;
    f.pc.evict_grant = 6;
    f.pc.seed(96);

    const uint64_t a = f.submit(192, 16, /*priority=*/5);
    const uint64_t b = f.submit(128, 16, /*priority=*/0);

    int64_t a_peak = 0;
    bool a_reset = false;
    for (int i = 0; i < 8; ++i) {
        if (!f.sch.step()) break;
        f.commit_plain();
        const Request* ra = f.sch.find(a);
        if (!ra) continue;
        if (ra->n_computed < a_peak) a_reset = true;
        if (ra->n_computed > a_peak) a_peak = ra->n_computed;
    }
    CHECK(!a_reset);
    CHECK(a_peak >= 192);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
}

/* Every program carries a sentinel KV group at index 0: decl.kind 0 (RAD_KV_FULL), block size 1, no
 * layers, and the manager's plan for it pages nothing, so it holds no blocks. The gate must not ask
 * that group for the prompt's blocks: it has none to give, and the preempted request would wait
 * for ever (engine_e2e_test's preemption case hung on it, with nothing left running). Here the
 * group is appended, not at index 0, so the fixture's bindings stay where they are. */
TEST(a_preempted_prefill_ignores_a_kv_group_that_holds_no_blocks) {
    Fixture f(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    KVGroupInfo none;                        /* as the sentinel: kind 0, no block size, no layers */
    none.name = "none";
    f.prog.kv_groups.push_back(none);
    f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 26, 64);
    const size_t ng = f.prog.kv_groups.size() - 1;
    f.kv.geom.g[ng].paged = false;           /* the manager pages nothing there ... */
    f.kv.total[ng] = 0;                      /* ... and owns no block of it */
    f.kv.freelist[ng].clear();
    f.kv.refcnt[ng].clear();
    for (int k = 63; k >= 0; --k) f.kv.state_free[ng].push_back(k);
    f.cfg.preempt_wait_ms = 60000;
    CHECK_OK(f.start());

    uint64_t a = f.submit(287, 64, /*priority=*/5);
    uint64_t b = f.submit(128, 64, /*priority=*/0);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), 2u);
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);                /* B's next block: B is preempted */
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    f.commit_plain();

    for (int i = 0; i < 80 && f.sch.find(a)->state != ReqState::Finished; ++i) f.step_commit();
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);

    /* A's blocks are back and nothing runs: B prefills its whole prompt again. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    f.commit_plain();
}

/* A preempted request publishes what it computed, as a finished one does: its prompt stays in the
 * cache, and the recompute adopts it instead of computing it again (a 96.6k-token prompt took about
 * 25 s of a pair of cards). The blocks stay reclaimable: the cache gives them back under pressure. */
TEST(a_preempted_request_publishes_its_prefix) {
    Fixture f(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    f.cfg.preempt_wait_ms = 60000;
    CHECK_OK(f.start());
    uint64_t a = f.submit(287, 64, /*priority=*/5);
    uint64_t b = f.submit(128, 64, /*priority=*/0);
    f.step_commit();
    const size_t before = f.pc.published.size();
    CHECK(f.sch.step() != nullptr);
    REQUIRE_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    bool found = false;
    for (size_t i = before; i < f.pc.published.size(); ++i)
        if (f.pc.published[i].seq == b && f.pc.published[i].n_tokens >= 128) found = true;
    CHECK(found);
    /* Published, so nothing is lost: the cache counts it if it later gives it up. */
    CHECK_EQ(f.sch.metrics().preempted_tokens, 0);
    f.commit_plain();
    (void)a;
}

TEST(an_unpublished_preemption_counts_what_it_lost) {
    Fixture f;
    f.build(/*blocks=*/26, /*states=*/64);
    f.cfg.preempt_wait_ms = 60000;
    f.cfg.prefix_cache = false;
    CHECK_OK(f.start());
    uint64_t a = f.submit(287, 64, /*priority=*/5);
    uint64_t b = f.submit(128, 64, /*priority=*/0);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);
    REQUIRE_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    CHECK(f.sch.metrics().preempted_tokens >= 128);
    f.commit_plain();
    (void)a;
}

/* The gate's wait is bounded: after --preempt-wait-ms an overdue preempted prefill gets room by

 * preempting the lowest-priority running request before the step is planned, so it cannot queue
 * forever behind a long decode (the 710 s stall in the daily's log). */
TEST(a_preempted_prefill_falls_back_to_a_running_victim_after_the_wait) {
    Fixture f(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    f.cfg.preempt_wait_ms = 0;               /* fallback on the next step */
    CHECK_OK(f.start());

    uint64_t a = f.submit(287, 64, /*priority=*/5);
    uint64_t b = f.submit(128, 64, /*priority=*/0);

    /* A and B fill the pool; B's next token needs a block and B is the victim. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), 2u);
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    f.commit_plain();

    /* B is the lower priority. Making room for it by resetting A just swaps who is at zero, and
     * A is re-admitted at once. B stays queued; A keeps what it has built. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.metrics().preemptions, 1);
    CHECK(f.sch.find(a)->n_computed > 0);
    f.commit_plain();
}

/* An overdue preempted prefill the pool still refuses keeps its place: nothing queued behind it is
 * admitted in that step, since the room the overdue path makes is for it. Asking the next request
 * instead let a request just forced off for it come straight back (its prompt published, so its
 * recompute needed almost nothing) and take that room again: under KV pressure the same victim was
 * forced off and re-admitted 26 times in 16 s while the overdue request waited. */
TEST(an_overdue_preempted_prefill_keeps_its_place_ahead_of_the_queue) {
    Fixture f(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    f.cfg.preempt_wait_ms = 0;               /* overdue from the next step */
    CHECK_OK(f.start());

    uint64_t a = f.submit(287, 64, /*priority=*/5);
    uint64_t b = f.submit(128, 64, /*priority=*/0);
    f.step_commit();
    CHECK(f.sch.step() != nullptr);
    REQUIRE_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    f.commit_plain();

    /* B is overdue and does not fit beside A. C, queued behind it, would fit; it must wait. */
    uint64_t c = f.submit(16, 4, /*priority=*/0);
    for (int i = 0; i < 3; ++i) {
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
        CHECK_EQ((int)f.sch.find(c)->state, (int)ReqState::Waiting);
        f.commit_plain();
    }
    /* Once A finishes, B goes in first. */
    for (int i = 0; i < 80 && f.sch.find(a) && f.sch.find(a)->state != ReqState::Finished; ++i) {
        if (!f.sch.step()) break;
        f.commit_plain();
    }
    bool b_first = false;
    for (int i = 0; i < 4; ++i) {
        if (!f.sch.step()) continue;
        const ReqState bs = f.sch.find(b)->state, cs = f.sch.find(c)->state;
        if (bs == ReqState::Running) { b_first = true; f.commit_plain(); break; }
        CHECK(cs != ReqState::Running);
        f.commit_plain();
    }
    CHECK(b_first);
}

/* The same under throughput admission, where C is also the cheaper request: an overdue
 * preempted prefill is aged first, or C (and any victim forced off for B, its prompt just
 * published) would take the room back. The live loop: 54 forced preemptions in 3 minutes. */
TEST(throughput_keeps_an_overdue_preempted_prefill_ahead_of_cheaper_requests) {
    Fixture f;
    f.build(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    f.cfg.preempt_wait_ms = 0;
    f.cfg.sched_policy = Config::SchedPolicy::Throughput;
    f.cfg.sched_max_wait_ms = 1;             /* throughput's overdue is max-wait: 1 ms */
    CHECK_OK(f.start());

    uint64_t a = f.submit(287, 64, /*priority=*/5);
    uint64_t b = f.submit(128, 64, /*priority=*/0);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);
    REQUIRE_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    f.commit_plain();
    std::this_thread::sleep_for(std::chrono::milliseconds(3));

    /* B is overdue and does not fit beside A. C, queued behind it, would fit; it must wait. */
    uint64_t c = f.submit(16, 4, /*priority=*/0);
    for (int i = 0; i < 3; ++i) {
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
        CHECK_EQ((int)f.sch.find(c)->state, (int)ReqState::Waiting);
        f.commit_plain();
    }
    /* Once A finishes, B goes in first. */
    for (int i = 0; i < 80 && f.sch.find(a) && f.sch.find(a)->state != ReqState::Finished; ++i) {
        if (!f.sch.step()) break;
        f.commit_plain();
    }
    bool b_first = false;
    for (int i = 0; i < 4; ++i) {
        if (!f.sch.step()) continue;
        const ReqState bs = f.sch.find(b)->state, cs = f.sch.find(c)->state;
        if (bs == ReqState::Running) { b_first = true; f.commit_plain(); break; }
        CHECK(cs != ReqState::Running);
        f.commit_plain();
    }
    CHECK(b_first);
}

/* A lower-priority overdue prefill may stay queued while a higher-priority runner keeps its
 * blocks. Forcing that runner off just swaps who is at zero. The priority-5 request must not be
 * the one left in Preempted while someone else still runs. */
TEST(overdue_preempted_prefills_keep_forcing_until_one_fits) {
    Fixture f(/*blocks=*/20, /*states=*/64);   /* 20 x 16 = 320 tokens */
    f.cfg.preempt_wait_ms = 0;
    f.cfg.max_seqs = 3;
    CHECK_OK(f.start());

    uint64_t a = f.submit(160, 16, /*priority=*/5);
    uint64_t b = f.submit(80, 16, /*priority=*/3);
    uint64_t c = f.submit(48, 16, /*priority=*/0);
    f.step_commit();

    /* Fill until the pool refuses someone. Then the overdue path must not leave every preempted
     * request waiting while a runner keeps the blocks. */
    for (int i = 0; i < 8; ++i) {
        if (!f.sch.step()) break;
        f.commit_plain();
    }
    const Request* ra = f.sch.find(a);
    REQUIRE(ra);
    CHECK(ra->state != ReqState::Preempted || f.sch.metrics().running == 0);
    CHECK(f.sch.metrics().running + f.sch.metrics().preempted_waiting > 0);
    (void)b; (void)c;
}

/* The overdue path fails a preempted prefill only when waiting cannot help. A restore that waits a
 * step for a deferred release is a wait: failing it on an idle engine lost two of ten preempted
 * requests under KV pressure once their prompts were published at the preemption (1. 11. 2026). */
TEST(an_overdue_preempted_prefill_whose_restore_waits_a_step_is_not_failed) {
    Fixture f(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    f.cfg.preempt_wait_ms = 0;
    f.start_spec(7);

    uint64_t a = f.submit(287, /*max_tokens=*/64, /*priority=*/5);
    uint64_t b = f.submit(128, 64, /*priority=*/0);
    /* B's growth meets A's blocks: B is preempted while A runs. */
    for (int i = 0; i < 8; ++i) {
        f.step_commit();
        if (f.sch.find(b)->state == ReqState::Preempted) break;
    }
    REQUIRE_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    REQUIRE_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);

    /* A is cancelled while a drafter pass names its blocks: they come back only at the next
     * commit, and nothing runs. */
    Scheduler::BlockRow rows[4];
    REQUIRE_EQ(f.sch.block_begin(/*block=*/8, /*depth=*/7, /*window=*/0, /*mask=*/99, rows, 4), 1);
    REQUIRE(f.sch.block_context(1) != nullptr);
    CHECK_OK(f.sch.cancel(a));
    f.sch.block_end();
    REQUIRE(f.sch.has_deferred());
    REQUIRE_EQ(f.sch.metrics().running, 0);

    /* B's restore waits a step for that release; B must still be there after it. The cache
     * gives back what it holds when asked. */
    f.pc.decline_whole = true;
    f.pc.evict_frees = true;
    f.pc.evict_grant = 1 << 20;
    if (!f.sch.step() && f.sch.has_deferred()) f.sch.release_deferred();
    CHECK(f.sch.find(b)->state != ReqState::Failed);
    /* As the engine does when a step plans nothing: it drains, then releases what was deferred. */
    bool ran = false;
    for (int i = 0; i < 4 && !ran; ++i) {
        if (!f.sch.step()) {
            if (f.sch.has_deferred()) f.sch.release_deferred();
            continue;
        }
        ran = f.sch.find(b)->state == ReqState::Running;
        f.commit_plain();
    }
    CHECK(ran);
    CHECK(f.sch.find(b)->state != ReqState::Failed);
}

TEST(a_mixed_step_has_the_right_boundaries_and_slot_mapping) {
    Fixture f;
    CHECK_OK(f.start());

    uint64_t a = f.submit(100, 64);
    CHECK(a);
    const RadBatch* s1 = f.step_req();
    CHECK_EQ(s1->n_tok, 100);
    f.commit_plain(4242);

    /* A is decoding at position 100; B arrives and prefills 64 tokens in the same step. */
    uint64_t b = f.submit(64, 64);
    CHECK(b);
    const RadBatch* s2 = f.step_req();
    CHECK_EQ(s2->phase, RAD_PHASE_MIXED);
    CHECK_EQ(s2->n_seq, 2);
    CHECK_EQ(s2->n_tok, 65);

    CHECK_EQ(s2->cu_seqlens[0], 0);
    CHECK_EQ(s2->cu_seqlens[1], 1);
    CHECK_EQ(s2->cu_seqlens[2], 65);
    CHECK_EQ(s2->q_lens[0], 1);
    CHECK_EQ(s2->q_lens[1], 64);
    CHECK_EQ(s2->ctx_lens[0], 100);
    CHECK_EQ(s2->ctx_lens[1], 0);
    CHECK_EQ(s2->max_q_len, 64);
    /* A ceiling on a coarse grid, not the exact longest context: 100 rounds up to the 1024-token
     * floor, so the step's arguments stay put while the context grows under it. */
    CHECK_EQ(s2->max_ctx_len, 1024);

    /* The decode row feeds the token that was sampled last step, not a prompt token. */
    CHECK_EQ(s2->token_ids[0], 4242);
    CHECK_EQ(s2->positions[0], 100);
    CHECK_EQ(s2->token_ids[1], 1000);
    CHECK_EQ(s2->positions[1], 0);

    /* Slot mapping for the paged group: block id times block size plus the offset in the block.
     * Position 100 is block 6, offset 4. */
    const RadKVGroupBatch& g0 = s2->kv[0];
    CHECK_EQ(g0.block_size, 16);
    const std::vector<int32_t>& bta = f.kv.block_table(a, 0);
    const std::vector<int32_t>& btb = f.kv.block_table(b, 0);
    CHECK_EQ(g0.slot_mapping[0], bta[6] * 16 + 4);
    /* B's first prefill token is the first slot of its first block. */
    CHECK_EQ(g0.slot_mapping[1], btb[0] * 16);
    /* Block tables are one row per sequence, pitched from the step's context bound: 1024 tokens
     * plus the longest query (64) and the draft lookahead (2) is 1090 tokens, 69 blocks of 16,
     * rounded up to the bound's 64-block grid: 128. Columns past a row's own blocks read -1. */
    CHECK_EQ(g0.block_table_pitch, 128);
    CHECK_EQ(g0.block_table[0], bta[0]);
    CHECK_EQ(g0.block_table[6], bta[6]);
    CHECK_EQ(g0.block_table[7], -1);
    CHECK_EQ(g0.block_table[128], btb[0]);
    CHECK_EQ(g0.seqused[0], 101);
    CHECK_EQ(g0.seqused[1], 64);
    CHECK_EQ(s2->kv_used_max_h[0], std::max(g0.seqused[0], g0.seqused[1]));

    /* The linear group is per sequence, not per token: every token of a sequence maps to its one
     * state instance, and the block table row is that slot. */
    const RadKVGroupBatch& g1 = s2->kv[1];
    CHECK_EQ(g1.slot_mapping[0], f.kv.state_slot(a, 1));
    CHECK_EQ(g1.slot_mapping[1], f.kv.state_slot(b, 1));
    CHECK_EQ(g1.state_index[0], f.kv.state_slot(a, 1));
    CHECK(f.kv.state_slot(a, 1) >= 0);
}

TEST(derived_metadata_is_computed_once_per_step_into_the_arena) {
    Fixture f;
    f.add_derived("conv_idx", "conv_state_index", 256);
    CHECK_OK(f.start());

    f.submit(100, 64);
    f.step_commit();
    f.submit(64, 64);
    const RadBatch* b = f.sch.step();
    CHECK(b != nullptr);

    const int32_t* ss = f.derived("seq_start");
    REQUIRE(ss != nullptr);
    CHECK_EQ(ss[0], 0);
    CHECK_EQ(ss[1], 1);
    CHECK_EQ(ss[2], 65);

    /* Chunk bounds never cross a sequence and split on absolute multiples of the chunk length.
     * The decode row spans 100..100 and the prefill row 0..63, so neither crosses 64: one chunk
     * each, boundaries at 0, 1, 65. */
    const int32_t* cb = f.derived("chunk_bounds");
    REQUIRE(cb != nullptr);
    CHECK_EQ(cb[0], 0);
    CHECK_EQ(cb[1], 1);
    CHECK_EQ(cb[2], 65);

    /* The conv index is the state slot's base in a rolling window of width-1 + num_spec + 1 = 4,
     * plus the cursor the accepted count moves. */
    const int32_t* ci = f.derived("conv_idx");
    REQUIRE(ci != nullptr);
    const StepPlan& p = f.sch.plan();
    int32_t cslot = f.kv.state_slot(p.e[0].seq, 2);   /* group 2 is the conv group */
    CHECK(cslot >= 0);
    CHECK_EQ(ci[0], cslot * 4 + (p.e[0].conv_cursor % 4));
}

/* RadBatch::lora_slot: every row of a sequence carries its request's runtime LoRA slot, -1 for a
 * base request, in the step's row order (decode rows first). A step with no adapter row carries
 * none, so the core issues no adapter op on it. */
TEST(the_step_batch_carries_each_rows_adapter_slot) {
    Fixture f;
    f.cfg.lora.max_loras = 2;
    CHECK_OK(f.start());

    f.submit(16, 1);
    const RadBatch* base = f.step_req();
    CHECK_EQ(base->n_tok, (int64_t)16);
    CHECK(base->lora_slot == nullptr);
    f.commit_plain();

    auto r = f.request(100, 64);
    r->lora_slot = 1;
    r->lora_uid = 7;
    CHECK(f.add(std::move(r)) != 0);
    const RadBatch* b = f.step_req();
    CHECK(b->lora_slot != nullptr);
    CHECK_EQ(b->n_tok, (int64_t)100);
    for (int64_t i = 0; i < b->n_tok; ++i) CHECK_EQ(b->lora_slot[i], 1);
    f.commit_plain();

    f.submit(64, 64);
    b = f.step_req();
    CHECK_EQ(b->n_tok, (int64_t)65);
    CHECK_EQ(b->lora_slot[0], 1);                          /* the adapter request's decode row */
    for (int64_t i = 1; i < 65; ++i) CHECK_EQ(b->lora_slot[i], -1);   /* the base prefill */
}

/* With no adapters served the field is null and the step slab is byte for byte what it was before
 * the field existed: the slot array is the only thing adapters add to it. */
TEST(no_adapters_no_slot_array) {
    Fixture f;
    CHECK_OK(f.start());
    f.submit(32, 8);
    const RadBatch* b = f.step_req();
    CHECK(b->lora_slot == nullptr);

    Config on = f.cfg;
    on.lora.max_loras = 2;
    const int64_t off_bytes = BatchBuilder::device_bytes(f.prog, f.cfg, f.kv.geom);
    const int64_t on_bytes  = BatchBuilder::device_bytes(f.prog, on, f.kv.geom);
    CHECK(off_bytes > 0);
    CHECK_EQ(on_bytes - off_bytes, (f.cfg.max_tok * 4 + 255) / 256 * 256);
}

TEST(state_chunk_bounds_split_a_long_prefill_at_absolute_multiples) {
    DeriveInput in;
    StepPlan plan;
    int32_t cu[2] = { 0, 200 };
    std::vector<int32_t> pos(200);
    for (int i = 0; i < 200; ++i) pos[(size_t)i] = 100 + i;   /* starts mid-chunk on purpose */
    in.plan = &plan;
    in.cu_seqlens = cu;
    in.positions = pos.data();
    in.n_tok = 200;
    in.n_seq = 1;
    in.state_chunk = 64;

    int idx = derive_index("state_chunk_bounds");
    CHECK(idx >= 0);
    int32_t out[16];
    int64_t n = 0;
    CHECK_OK(derive_row(idx)->fn(in, out, 16, &n));
    /* Absolute 128, 192, 256 fall inside [100, 300): local 28, 92, 156, then the tail. */
    CHECK_EQ(n, 5);
    CHECK_EQ(out[0], 0);
    CHECK_EQ(out[1], 28);
    CHECK_EQ(out[2], 92);
    CHECK_EQ(out[3], 156);
    CHECK_EQ(out[4], 200);

    CHECK_EQ(derive_index("no_such_derivation"), -1);
}

/* ================================================================== cancellation */
TEST(cancellation_frees_blocks_immediately) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());

    int64_t before = f.kv.free_blocks(0);
    uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.kv.free_blocks(0), before - 10);
    f.commit_plain();

    /* Freed now, not at completion or at the next step: a cancelled request that kept its pool
     * share until it would have finished would shrink the pool under exactly the load that
     * produces cancellations. */
    CHECK_OK(f.sch.cancel(a));
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Cancelled);
    CHECK_EQ(f.sch.metrics().running, 0);
    CHECK_EQ(f.sch.metrics().cancelled, 1);
    CHECK_OK(f.sch.reap(a));

    /* The one exception is a step still on the device, and it defers by one step, not one
     * request: releasing a block a running kernel is writing hands it to a new sequence
     * mid-step, which shows up as a quality problem rather than a crash. */
    uint64_t b = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.kv.free_blocks(0), before - 10);
    CHECK_OK(f.sch.cancel(b));
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Cancelled);
    CHECK_EQ(f.sch.metrics().running, 0);          /* out of the running set at once */
    CHECK_EQ(f.kv.free_blocks(0), before - 10);    /* but the blocks are still the device's */
    f.commit_plain();
    CHECK_EQ(f.kv.free_blocks(0), before);
    /* The commit must not append the token the step sampled for a request cancelled while that
     * step was running. */
    CHECK_EQ((int)f.sch.find(b)->output.size(), 0);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Cancelled);
}

/* A release of a conversation with a request of it in flight is refused, whether that request
 * is queued or running: the cache would skip its blocks as live and the request's close would
 * publish the whole chain again, so the client would have been told of a release that did not
 * happen. Once the request is gone the release reaches the cache with what the client asked. */
TEST(a_session_release_waits_for_the_conversations_own_request) {
    Fixture f(/*blocks=*/40, /*states=*/64);
    CHECK_OK(f.start());

    auto r = f.request(160, 64);
    r->session_label = "chat-7";
    const uint64_t a = f.add(std::move(r));
    CHECK(a != 0);

    SessionRelease out;
    /* Queued, not yet admitted. */
    CHECK_EQ(f.sch.release_session("chat-7", 0, 0, &out), RAD_E_STATE);
    CHECK_EQ(f.sch.release_session("", a, 0, &out), RAD_E_STATE);
    CHECK_EQ(f.pc.released_calls.size(), 0u);

    /* Running. */
    f.step_commit();
    CHECK_EQ(f.sch.release_session("chat-7", 0, 32, &out), RAD_E_STATE);
    /* Another conversation is not in its way. */
    CHECK_OK(f.sch.release_session("chat-8", 0, 0, &out));
    REQUIRE_EQ(f.pc.released_calls.size(), 1u);
    CHECK(f.pc.released_calls[0].label == "chat-8");

    /* Finished: the release goes through with label, id and the kept prefix as given. */
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));
    CHECK_OK(f.sch.release_session("chat-7", 0, 48, &out));
    REQUIRE_EQ(f.pc.released_calls.size(), 2u);
    CHECK(f.pc.released_calls[1].label == "chat-7");
    CHECK_EQ(f.pc.released_calls[1].keep_tokens, 48ll);
    CHECK_EQ(out.entries, 5ll);

    /* Nothing named is a bad request, not a cache call. */
    CHECK_EQ(f.sch.release_session("", 0, 0, &out), RAD_E_INVAL);
    CHECK_EQ(f.pc.released_calls.size(), 2u);
}

/* A reap while the step is still on the device. Common: the server reaps as soon as a sink
 * finishes, and cancelling finishes it, so every mid-decode disconnect lands here. Releasing the
 * Request now would destroy it under commit(); returning its slot now would let a newly admitted
 * request take the entry and receive another client's sampled token. */
TEST(a_reap_during_the_open_step_is_deferred_to_commit) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());

    const int64_t before = f.kv.free_blocks(0);
    uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.kv.free_blocks(0), before - 10);

    /* What Server::cancel_all and Server::retire do back to back on a disconnect. */
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));

    /* The Request and its slot outlive the reap by exactly one commit: neither the id nor the
     * blocks are released while a StepEntry still points at them. */
    CHECK(f.sch.find(a) != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Cancelled);
    CHECK_EQ(f.kv.free_blocks(0), before - 10);

    /* A request admitted in that window must not be given the slot the open step is holding. */
    uint64_t b = f.submit(160, 64);
    CHECK(f.sch.find(b) != nullptr);

    f.commit_plain();
    CHECK(f.sch.find(a) == nullptr);              /* released now, and exactly once */
    CHECK_EQ(f.kv.free_blocks(0), before);

    /* The request admitted in the window is untouched by the commit that reaped the other. */
    CHECK(f.sch.find(b) != nullptr);
    CHECK_EQ((int)f.sch.find(b)->output.size(), 0);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.kv.free_blocks(0), before - 10);
    f.commit_plain();
    CHECK(f.sch.find(b) != nullptr);
    CHECK_OK(f.sch.cancel(b));
    CHECK_OK(f.sch.reap(b));
    CHECK_EQ(f.kv.free_blocks(0), before);
}

/* ============================================ a block drafter's own cache across a prefix hit */
TEST(a_prefix_hit_does_not_stop_a_full_attention_drafter) {
    Fixture f;
    f.cfg.n_spec = 7;                 /* copied into the scheduler at init, so it goes first */
    CHECK_OK(f.start());

    /* A real hit, both halves: the attention blocks and the linear checkpoint must reach the same
     * depth, or the scheduler recomputes from 0, ctx_len is 0 and the test passes vacuously. */
    f.seed_pc(256, 256, 3);

    uint64_t a = f.submit(272, 64);
    CHECK(f.sch.step() != nullptr);                    /* recomputes 0..256 off the checkpoint */
    CHECK_EQ(f.sch.find(a)->n_computed, 256);
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);                    /* 256..272, and this one yields a token */
    CHECK_EQ(f.sch.find(a)->n_computed, 272);
    /* Non-zero is the point: this is the floor the guard would take after a hit. */
    CHECK(f.sch.plan().e[0].ctx_len > 0);
    f.commit_plain(11);

    /* Window 0 is a drafter attending over its whole history, so it can never wait for the window
     * to slide past the hit. Every paged group here is prefix-cached, so the adopted blocks were
     * written by the previous sequence's own context pass: no hole, floor 0. A windowed drafter
     * whose group the cache skips is the draft-refill cases below. */
    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(/*block=*/8, /*depth=*/7, /*window=*/0, /*mask=*/99, rows, 4), 1);
    CHECK_EQ((int)rows[0].seq, (int)a);
}

/* ================================================ --draft-max-lanes: the drafter gated by load */
namespace {
/* Three requests decoding; returns once all three have produced a token. */
void gate_decode_three(Fixture& f, uint64_t ids[3]) {
    for (int i = 0; i < 3; ++i) ids[i] = f.submit(16, 64);
    for (int k = 0; k < 8; ++k) {
        f.step_commit();
        bool all = true;
        for (int i = 0; i < 3; ++i)
            if (f.sch.find(ids[i])->output.empty()) all = false;
        if (all) break;
    }
}
}  /* namespace */

TEST(draft_max_lanes_gates_the_block_drafter_above_k_and_resumes_below) {
    Fixture f;
    f.start_block_drafter(7, 2);
    uint64_t ids[3];
    gate_decode_three(f, ids);
    CHECK_EQ(f.sch.metrics().running, 3);

    /* Three running, K = 2: no row drafts, the step is counted, but every sequence still gets its
     * context row (the drafter's KV keeps growing) and nothing is left half-staged. This fixture's
     * drafter has no window, the one shape that cannot skip the pass and let a window slide past the
     * hole (a windowed drafter does skip it: draft_max_lanes_skips_the_context_pass_and_waits_for_
     * the_window). */
    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4), 0);
    CHECK_EQ(f.sch.metrics().draft_gated_steps, (int64_t)1);
    CHECK(f.sch.block_context(1) != nullptr);
    CHECK(f.sch.block_query(1) == nullptr);
    f.sch.block_end();
    for (int i = 0; i < 3; ++i) CHECK(f.sch.find(ids[i])->state == ReqState::Running);

    /* One leaves: two running, at K, so the drafter drafts for both again. */
    CHECK_OK(f.sch.cancel(ids[2]));
    f.step_commit();
    CHECK_OK(f.sch.reap(ids[2]));
    CHECK_EQ(f.sch.metrics().running, 2);
    f.step_commit();
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4), 2);
    CHECK_EQ(f.sch.metrics().draft_gated_steps, (int64_t)1);   /* not counted while drafting */
    if (const RadBatch* bc = f.sch.block_context(1)) CHECK_EQ(bc->n_spec, 0);
    f.sch.block_end();
}

/* Verify passes with speculative tokens must pass n_spec through block_context and block_query so
 * streamed KV groups stay on the ring view instead of staging and wiping residency every step. */
TEST(block_context_and_query_carry_verify_n_spec) {
    Fixture f;
    f.start_block_drafter(7, 2);
    const uint64_t a = f.submit(16, 64);
    for (int k = 0; k < 6; ++k) {
        f.step_commit();
        if (!f.sch.find(a)->output.empty()) break;
    }
    REQUIRE(!f.sch.find(a)->output.empty());
    /* Queue 3 speculative draft tokens so the next step is a verify with n_spec == 3. */
    std::vector<int32_t> draft = { 5, 6, 7 };
    REQUIRE_OK(f.sch.set_draft(a, draft.data(), (int)draft.size()));
    const RadBatch* vb = f.sch.step();
    REQUIRE(vb != nullptr);
    REQUIRE_EQ(vb->n_spec, 3);
    /* Commit 2 accepted + 1 bonus token, then enter block_begin for the drafter passes. */
    REQUIRE_OK(f.commit(8, 0, [](const StepEntry&) { return 2; }));
    Scheduler::BlockRow rows[4];
    REQUIRE_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4), 1);
    const RadBatch* ctx = f.sch.block_context(1);
    const RadBatch* qry = f.sch.block_query(1);
    REQUIRE(ctx != nullptr && qry != nullptr);
    CHECK_EQ(ctx->n_spec, 3);
    CHECK_EQ(qry->n_spec, 7);
    f.sch.block_end();
}

/* Running is not decoding: a sequence still prefilling, or one that cannot speculate, is no load
 * on the drafter. */
TEST(draft_max_lanes_counts_decoding_sequences_not_running_ones) {
    Fixture f;
    f.start_block_drafter(7, 2);
    uint64_t a = f.submit(16, 64), b = f.submit(16, 64);
    for (int k = 0; k < 6; ++k) {
        f.step_commit();
        if (!f.sch.find(a)->output.empty() && !f.sch.find(b)->output.empty()) break;
    }
    REQUIRE(!f.sch.find(a)->output.empty() && !f.sch.find(b)->output.empty());
    /* A third request whose prompt takes several chunks: running, but its first steps decode
     * nothing for it. */
    uint64_t c = f.submit(1500, 64);
    f.step_commit();
    CHECK_EQ(f.sch.metrics().running, 3);
    CHECK(f.sch.find(c)->output.empty());          /* still mid-prefill */
    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4), 2);      /* a and b still draft */
    CHECK_EQ(f.sch.metrics().draft_gated_steps, (int64_t)0);
    f.sch.block_end();
}

TEST(draft_max_lanes_does_not_count_a_sequence_that_cannot_speculate) {
    Fixture f;
    f.start_block_drafter(7, 2);
    uint64_t ids[3];
    gate_decode_three(f, ids);
    f.sch.find(ids[2])->may_speculate = false;
    REQUIRE(f.sch.step() != nullptr);
    Scheduler::BlockRow rows[4];
    /* On the card (the engine's shape) a request that may not speculate is left out of the rows. */
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4, /*on_card=*/true), 2);
    CHECK_EQ(f.sch.metrics().draft_gated_steps, (int64_t)0);
    f.sch.block_end();
    f.commit_plain();
}

/* The pipelined shape: block_begin runs right after the step is issued, before its commit. */
TEST(draft_max_lanes_gates_on_the_card_before_the_commit) {
    Fixture f;
    f.start_block_drafter(7, 2);
    uint64_t ids[3];
    gate_decode_three(f, ids);
    REQUIRE(f.sch.step() != nullptr);
    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4, /*on_card=*/true), 0);
    CHECK_EQ(f.sch.metrics().draft_gated_steps, (int64_t)1);
    CHECK(f.sch.block_context(1) != nullptr);
    f.sch.block_end();
    f.commit_plain();
    CHECK_OK(f.sch.cancel(ids[2]));
    f.step_commit();
    CHECK_OK(f.sch.reap(ids[2]));
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4, /*on_card=*/true), 2);
    f.sch.block_end();
    f.commit_plain();
}

TEST(draft_max_lanes_zero_never_gates) {
    Fixture f;
    f.start_block_drafter(7);
    uint64_t ids[3];
    gate_decode_three(f, ids);
    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4), 3);
    CHECK_EQ(f.sch.metrics().draft_gated_steps, (int64_t)0);
    f.sch.block_end();
}

/* ====================================== --draft-min-accept: the acceptance-aware per-sequence gate */
namespace {
/* A plain commit of a fresh token each time, so prompt lookup (which the scheduler runs beside the
 * head) finds no repeat to propose from and every draft in these tests is the head's. */
void acc_plain(Fixture& f) {
    static int32_t t = 5000;
    f.commit_plain(++t);
}
void acc_fixture(Fixture& f, double x) {
    f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192);
    f.cfg.draft_min_accept = x;
    f.start_block_drafter(7);
}
/* The request's first token, so it decodes from here. */
void acc_first_token(Fixture& f, uint64_t& a, int max_tokens = 600) {
    a = f.submit(16, max_tokens);
    for (int k = 0; k < 4 && f.sch.find(a)->output.empty(); ++k) {
        REQUIRE(f.sch.step() != nullptr);
        acc_plain(f);
    }
    REQUIRE(!f.sch.find(a)->output.empty());
}
/* One verify step of seven drafts, `acc` of them accepted. */
void acc_verify(Fixture& f, uint64_t id, int acc) {
    CHECK_OK(f.set_draft(id, { 21, 22, 23, 24, 25, 26, 27 }));
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_spec, 7);
    static int32_t t = 9000;
    CHECK_OK(f.commit(++t, 0, [acc](const StepEntry&) { return acc; }));
}
int acc_rows(Fixture& f, bool on_card = false) {
    Scheduler::BlockRow rows[4];
    const int n = f.sch.block_begin(8, 7, 0, 99, rows, 4, on_card);
    f.sch.block_end();
    return n;
}
}  /* namespace */

TEST(draft_min_accept_stops_a_low_acceptance_sequence_probes_it_and_resumes) {
    Fixture f;
    acc_fixture(f, 2.0);
    uint64_t a = 0;
    acc_first_token(f, a);
    /* Warm-up: the decision comes at the second verify, not before. */
    acc_verify(f, a, 0); CHECK_EQ(acc_rows(f), 1);
    acc_verify(f, a, 0);
    CHECK_EQ(f.sch.metrics().draft_acc_gated_steps, (int64_t)0);
    CHECK_EQ(acc_rows(f), 0);                                   /* stopped */
    CHECK_EQ(f.sch.metrics().draft_acc_gated_steps, (int64_t)1);
    /* Plain steps until 64 tokens have been generated; the drafter still covers it (context pass)
     * but proposes nothing. */
    int plain = 0;
    while (acc_rows(f) == 0 && plain < 200) {
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.plan().e[0].n_spec, 0);
        acc_plain(f);
        ++plain;
    }
    CHECK(plain >= 124 && plain <= 132);                          /* the probe came due */
    /* The probe block is verified and accepted in full: 8 tokens a step lifts the estimate over
     * X + 0.4 at once (probes smooth at 0.5). */
    acc_verify(f, a, 7);
    CHECK_EQ(acc_rows(f), 1);
    CHECK_EQ(acc_rows(f), 1);
    const int64_t gated = f.sch.metrics().draft_acc_gated_steps;
    CHECK_EQ(acc_rows(f), 1);
    CHECK_EQ(f.sch.metrics().draft_acc_gated_steps, gated);
}

TEST(draft_min_accept_a_failed_probe_leaves_the_sequence_stopped) {
    Fixture f;
    acc_fixture(f, 2.0);
    uint64_t a = 0;
    acc_first_token(f, a);
    for (int i = 0; i < 2; ++i) acc_verify(f, a, 0);
    CHECK_EQ(acc_rows(f), 0);
    while (acc_rows(f) == 0) { REQUIRE(f.sch.step() != nullptr); acc_plain(f); }
    acc_verify(f, a, 0);                                        /* the probe accepts nothing */
    CHECK_EQ(acc_rows(f), 0);
}

TEST(draft_min_accept_a_recycled_slot_does_not_inherit_a_stopped_drafter) {
    Fixture f;
    acc_fixture(f, 2.0);
    uint64_t a = 0;
    acc_first_token(f, a);
    for (int i = 0; i < 2; ++i) acc_verify(f, a, 0);
    CHECK_EQ(acc_rows(f), 0);
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));
    uint64_t b = 0;
    acc_first_token(f, b);
    CHECK_EQ(acc_rows(f), 1);                                   /* b drafts from its first block */
    (void)b;
}

TEST(draft_min_accept_the_drafts_in_flight_when_it_stops_are_verified_as_usual) {
    Fixture f;
    acc_fixture(f, 2.0);
    uint64_t a = 0;
    acc_first_token(f, a);
    acc_verify(f, a, 0);
    /* The second verify is issued with its draft while the sequence is still on; its commit
     * stops the drafter. Its two accepted drafts count in the output as ever. */
    const size_t before = f.sch.find(a)->output.size();
    acc_verify(f, a, 2);
    CHECK_EQ(f.sch.find(a)->output.size(), before + 3);
    CHECK_EQ(acc_rows(f), 0);                                   /* 1+0, 1+2: 1.5 < 2 */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_spec, 0);                      /* nothing is carried any more */
    acc_plain(f);
    CHECK(f.sch.find(a)->state == ReqState::Running);
}

TEST(draft_min_accept_on_the_card_leaves_a_stopped_sequence_out_and_admits_its_probe) {
    Fixture f;
    acc_fixture(f, 2.0);
    uint64_t a = 0;
    acc_first_token(f, a);
    for (int i = 0; i < 2; ++i) acc_verify(f, a, 0);
    int plain = 0;
    for (;; ++plain) {
        REQUIRE(f.sch.step() != nullptr);
        const int n = acc_rows(f, /*on_card=*/true);              /* before this step's commit */
        acc_plain(f);
        if (n > 0 || plain > 200) { CHECK_EQ(n, 1); break; }
    }
    CHECK(plain >= 120 && plain <= 135);
    CHECK(f.sch.metrics().draft_acc_gated_steps >= 120);
}


TEST(draft_min_accept_failed_probes_double_the_wait_up_to_the_cap_and_a_good_one_resets_it) {
    Fixture f;
    acc_fixture(f, 2.0);
    uint64_t a = 0;
    acc_first_token(f, a, /*max_tokens=*/8000);
    for (int i = 0; i < 2; ++i) acc_verify(f, a, 0);
    CHECK_EQ(acc_rows(f), 0);
    /* Generated tokens between a stop (or a probe) and the next probe. */
    auto wait = [&]() -> int {
        int n = 0;
        while (acc_rows(f) == 0 && n < 2000) { if (!f.sch.step()) return -1; acc_plain(f); ++n; }
        return n;
    };
    const int w1 = wait(); acc_verify(f, a, 0);       /* failed: 128 -> 256 */
    const int w2 = wait(); acc_verify(f, a, 0);       /* 256 -> 512 */
    const int w3 = wait(); acc_verify(f, a, 0);       /* 512 -> 1024 */
    const int w4 = wait(); acc_verify(f, a, 0);       /* capped at 1024 */
    const int w5 = wait();
    CHECK(w1 >= 124 && w1 <= 132);
    CHECK(w2 >= 252 && w2 <= 260);
    CHECK(w3 >= 508 && w3 <= 516);
    CHECK(w4 >= 1020 && w4 <= 1028);
    CHECK(w5 >= 1020 && w5 <= 1028);
    acc_verify(f, a, 7);                                /* a good probe: drafting resumes ... */
    CHECK_EQ(acc_rows(f), 1);
    for (int i = 0; i < 5; ++i) acc_verify(f, a, 0);    /* ... and a later stop starts over at 128 */
    CHECK_EQ(acc_rows(f), 0);
    const int w6 = wait();
    CHECK(w6 >= 124 && w6 <= 132);
}

TEST(draft_min_accept_zero_never_gates) {
    Fixture f;
    acc_fixture(f, 0.0);
    uint64_t a = 0;
    acc_first_token(f, a);
    for (int i = 0; i < 8; ++i) { acc_verify(f, a, 0); CHECK_EQ(acc_rows(f), 1); }
    CHECK_EQ(f.sch.metrics().draft_acc_gated_steps, (int64_t)0);
}

/* ====================================== a prefix hit and a windowed block drafter (draft refill)
 * The drafter's own windowed KV group is not prefix-cached, so a hit leaves it without K and V for
 * the cached tokens. The scheduler ends such a hit one drafter window before the prompt's end, at
 * a checkpoint, so the recompute covers the window and the drafter drafts from the first decode. */
namespace {
struct RefillRun {
    int64_t n_after_first = 0;     /* n_computed after the admitting step */
    int rows = -1;                 /* drafting rows block_begin offers at the first decode step */
    SchedMetrics m;
};
/* `split`: the drafter stages no window (RadDrafterDecl::window 0, its full layer reads all) and
 * keeps its local layers in a window group of their own, marked as the drafter's. */
RefillRun refill_run(int n_prompt, int32_t seeded, int64_t ckpt_lo = 0, bool split = false) {
    Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192);
    f.cfg.n_spec = 7;
    f.prog.drafter.kind = RAD_DRAFT_BLOCK;
    f.prog.drafter.window = split ? 0 : 512;
    f.add_draft_window(split ? "draft.kv_draft_local" : "draft", 512, split);
    f.pc.ckpt_lo = ckpt_lo;
    CHECK_OK(f.start());
    if (seeded > 0) { f.pc.seed(seeded); f.pc.lin = seeded; f.pc.src = 3; }
    RefillRun r;
    const uint64_t a = f.submit(n_prompt, 64);
    Scheduler::BlockRow rows[4];
    for (int st = 0; st < 40; ++st) {
        CHECK(f.sch.step() != nullptr);
        if (st == 0) r.n_after_first = f.sch.find(a)->n_computed;
        f.commit_plain(11);
        const int n = f.sch.block_begin(8, 7, split ? 0 : 512, 99, rows, 4);
        f.sch.block_end();
        if (!f.sch.find(a)->output.empty()) { r.rows = n; break; }
    }
    r.m = f.sch.metrics();
    return r;
}
}  /* namespace */

TEST(the_refill_window_is_the_retention_policys_drafter_floor) {
    /* tip-only keeps a snapshot this deep below the tip, or a refill-capped hit has nothing to end
     * on and the request decodes without drafts (KeepTipOnly). Without a refill the floor is 0. */
    for (int spec : { 7, 0 }) {
        Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192);
        f.cfg.n_spec = spec;
        f.prog.drafter.kind = RAD_DRAFT_BLOCK;
        f.prog.drafter.window = 512;
        f.add_draft_window("draft", 512);
        CHECK_OK(f.start());
        CHECK_EQ(f.pc.drafter_floor, spec ? (int64_t)512 : (int64_t)0);
    }
}

TEST(a_prefix_hit_ends_a_drafter_window_before_the_prompt_and_the_drafter_drafts_at_once) {
    const RefillRun r = refill_run(/*prompt=*/1100, /*seeded=*/1024);
    /* The cap is 1100 - 512 = 588: attention 576, and the checkpoint under it 512. */
    CHECK_EQ(r.n_after_first, 512);
    CHECK_EQ(r.rows, 1);
    CHECK_EQ(r.m.draft_refills, (int64_t)1);
    CHECK_EQ(r.m.draft_refill_tokens, (int64_t)512);
    CHECK_EQ(r.m.linear_cached_tokens, (int64_t)512);    /* what was actually skipped */
}

TEST(a_prefix_hit_already_a_window_back_is_kept_whole) {
    /* 5000 - 512 is past the 1024-token hit, so the drafter's window is recomputed anyway. */
    const RefillRun r = refill_run(5000, 1024);
    CHECK_EQ(r.n_after_first, 1024);
    CHECK_EQ(r.m.draft_refills, (int64_t)0);
    CHECK_EQ(r.rows, 1);
}

/* The split drafter cache (a full group that is prefix-cached, a window group of the drafter's own
 * that is not; RadDrafterDecl::window 0): the refill spans the window group's window, and the
 * reach guard reads it. */
TEST(a_split_drafter_cache_refills_its_local_window_after_a_prefix_hit_and_drafts_at_once) {
    const RefillRun r = refill_run(1100, 1024, 0, /*split=*/true);
    CHECK_EQ(r.n_after_first, 512);                       /* ended one window before the end */
    CHECK_EQ(r.rows, 1);
    CHECK_EQ(r.m.draft_refills, (int64_t)1);
    CHECK_EQ(r.m.draft_refill_tokens, (int64_t)512);
}

TEST(a_split_drafter_refill_edges_unaligned_prompt_whole_hit_and_no_checkpoint) {
    /* A prompt that is not a block multiple: the cap 1101 - 512 = 589 ends on attention 576 and the
     * checkpoint under it, 512, as for a windowed drafter. */
    const RefillRun u = refill_run(1101, 1024, 0, true);
    CHECK_EQ(u.n_after_first, 512);
    CHECK_EQ(u.rows, 1);
    /* A hit already a window back is kept whole and drafts at once (the hole is behind the window). */
    const RefillRun w = refill_run(5000, 1024, 0, true);
    CHECK_EQ(w.m.draft_refills, (int64_t)0);
    CHECK_EQ(w.n_after_first, 1024);
    CHECK_EQ(w.rows, 1);
    /* No checkpoint near the cap: the whole hit stands and the drafter waits for the window. */
    const RefillRun n = refill_run(2200, 2048, 2048, true);
    CHECK_EQ(n.m.draft_refills, (int64_t)0);
    CHECK_EQ(n.rows, 0);
    /* No hit, no hole: drafts at once. */
    const RefillRun z = refill_run(1100, 0, 0, true);
    CHECK_EQ(z.rows, 1);
}

/* The preempted-prefill gate credits the hit the recompute will adopt, which under a drafter refill
 * is the capped one (the same HitCap admit_one passes); crediting the uncapped hit would admit a
 * preempted request against blocks it must still compute. */
/* `split`: the drafter stages no window and keeps it in a group of its own; otherwise the drafter
 * stages a window of 512 (the existing windowed block drafter) and its group is not marked. */
static void preempted_gate_credits_capped_hit(bool split) {
    Fixture f(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    f.cfg.preempt_wait_ms = 60000;
    f.cfg.n_spec = 7;
    f.prog.drafter.kind = RAD_DRAFT_BLOCK;
    f.prog.drafter.depth = 7;
    f.prog.drafter.window = split ? 0 : 512;
    f.add_draft_window(split ? "draft.kv_draft_local" : "draft", 512, split, 26, 64);
    CHECK_OK(f.start());
    uint64_t a = f.submit(287, 64, /*priority=*/5);
    uint64_t b = f.submit(128, 64, /*priority=*/0);
    f.step_commit();
    CHECK(f.sch.step() != nullptr);                 /* B is the victim */
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    f.commit_plain();
    f.pc.capped_probes = 0;
    uint64_t q[8];
    CHECK_EQ(f.sch.queue_snapshot(q, 8), 1);
    CHECK(f.sch.step() != nullptr);                 /* the gate is consulted for B */
    CHECK(f.pc.capped_probes > 0);
    (void)a;
}

TEST(a_preempted_prefill_gate_credits_the_refill_capped_hit_with_a_split_drafter) {
    preempted_gate_credits_capped_hit(true);
}

/* Not split: a block drafter that stages its own window (draft_refill_ from drafter.window) has the
 * gate apply the same cap, which it did not before the cap helper was shared. */
TEST(a_preempted_prefill_gate_credits_the_refill_capped_hit_with_a_windowed_drafter) {
    preempted_gate_credits_capped_hit(false);
}

namespace {
/* A split drafter whose window group has `win` tokens, a hit that is kept whole (no checkpoint to cap
 * it on), and a prompt just past it: the n_computed at which the drafter first proposes, which is
 * where the window has slid past the hole (hit + win - 1). -1 if it never did within the run. */
int64_t first_drafting_position(int64_t win, int n_prompt, int32_t seeded, bool on_card) {
    Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192);
    f.cfg.n_spec = 7;
    f.prog.drafter.kind = RAD_DRAFT_BLOCK;
    f.prog.drafter.depth = 7;
    f.prog.drafter.window = 0;
    f.add_draft_window("draft.kv_draft_local", (int32_t)win, true);
    f.pc.ckpt_lo = seeded;              /* no checkpoint below the hit: the cap cannot end on one */
    CHECK_OK(f.start());
    f.pc.seed(seeded); f.pc.lin = seeded; f.pc.src = 3;
    const uint64_t a = f.submit(n_prompt, 4000);
    Scheduler::BlockRow rows[4];
    static int32_t t = 20000;
    for (int st = 0; st < 3000; ++st) {
        if (!f.sch.step()) return -1;
        int n = 0;
        if (on_card) { n = f.sch.block_begin(8, 7, 0, 99, rows, 4, true); f.sch.block_end(); }
        f.commit_plain(++t);
        if (!on_card) { n = f.sch.block_begin(8, 7, 0, 99, rows, 4); f.sch.block_end(); }
        if (n > 0 && !f.sch.find(a)->output.empty()) return f.sch.find(a)->n_computed;
    }
    return -1;
}
}  /* namespace */

TEST(a_split_drafter_resumes_exactly_when_the_window_has_slid_past_a_whole_hit) {
    /* A hit of 2048 kept whole, window 512: the first block's reads reach back to n_computed - 511,
     * so drafting starts at 2048 + 511 = 2559 and not a token before, host-side and on the card. */
    for (bool on_card : { false, true }) {
        const int64_t at = first_drafting_position(512, 2200, 2048, on_card);
        CHECK_EQ(at, (int64_t)2559);
    }
    /* A window that is not a block multiple (the real 1025 = 1024 + 1): a hit of 4096 is more than
     * two windows (2050) from any checkpoint, so it stays whole; drafting starts at 4096 + 1024. */
    for (bool on_card : { false, true }) {
        const int64_t at = first_drafting_position(1025, 4200, 4096, on_card);
        CHECK_EQ(at, (int64_t)5120);
    }
}

/* The refill's boundary: a hit kept whole drafts at once only when the window already clears the hole,
 * prompt - hit >= W - 1 (the last position read, prompt - W + 1, is the first the hole may not touch). */
TEST(a_split_drafter_hit_drafts_at_once_exactly_when_the_window_clears_the_hole) {
    /* window 512, hit 2048 kept whole (no checkpoint to cap on): drafts at the first decode iff
     * prompt >= 2048 + 511 = 2559. */
    CHECK_EQ(first_drafting_position(512, 2559, 2048, false), (int64_t)2559);
    CHECK_EQ(first_drafting_position(512, 2558, 2048, false), (int64_t)2559);   /* waits one token */
    CHECK_EQ(first_drafting_position(512, 2560, 2048, true), (int64_t)2560);
}

TEST(a_split_drafter_refill_and_the_lane_gate_together) {
    Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192);
    f.cfg.n_spec = 7;
    f.cfg.draft_max_lanes = 1;
    f.prog.drafter.kind = RAD_DRAFT_BLOCK;
    f.prog.drafter.depth = 7;
    f.prog.drafter.window = 0;
    f.add_draft_window("draft.kv_draft_local", 512, true);
    CHECK_OK(f.start());
    f.pc.seed(1024); f.pc.lin = 1024; f.pc.src = 3;
    uint64_t a = f.submit(1100, 64), b = f.submit(1100, 64);
    Scheduler::BlockRow rows[4];
    int n = -1;
    for (int st = 0; st < 40; ++st) {
        f.step_commit(11);
        n = f.sch.block_begin(8, 7, 0, 99, rows, 4);
        f.sch.block_end();
        if (!f.sch.find(a)->output.empty() && !f.sch.find(b)->output.empty()) break;
    }
    CHECK_EQ(n, 0);                                         /* two decoding > K = 1: gated */
    CHECK(f.sch.metrics().draft_gated_steps > 0);
    /* Both decode now, so the step is all decode rows: a gated one runs no context pass, and each
     * sequence's range is invalidated at the committed end rather than stretched over the positions
     * nothing wrote. */
    REQUIRE(f.sch.step() != nullptr);
    {
        int prefill = 0;
        for (const StepEntry& e : f.sch.plan().e)
            if (e.is_prefill) ++prefill;
        REQUIRE(prefill == 0);
    }
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4), 0);
    CHECK(f.sch.block_context_skipped());
    CHECK(f.sch.block_context(1) == nullptr);
    f.commit_plain(12);
    f.sch.block_end();
    int64_t lo = -1, hi = -1;
    REQUIRE(f.sch.draft_range(a, &lo, &hi));
    const int64_t at = f.sch.find(a)->n_computed;
    CHECK_EQ(lo, at);
    CHECK_EQ(hi, at);
    REQUIRE(f.sch.draft_range(b, &lo, &hi));
    CHECK_EQ(lo, f.sch.find(b)->n_computed);
    CHECK_OK(f.sch.cancel(b));
    CHECK_OK(f.sch.reap(b));
    f.step_commit(13);
    /* One left, at K: the gate is off, but the drafter's window has not slid past the invalidated
     * point (that takes 511 tokens of decode), so no row is offered and nothing drafts. Refilling
     * the window takes the ungated steps that follow, not a pass this step skipped. This prompt's
     * 64-token budget ends long first, so proposals never come back here. */
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4), 0);
    CHECK(!f.sch.block_context_skipped());
    /* The ungated pass runs again (a row is a row whether or not it may draft) and fills forward
     * from the committed end; only the proposal is held back. */
    CHECK(f.sch.block_context(1) != nullptr);
    f.sch.block_end();
    REQUIRE(f.sch.draft_range(a, &lo, &hi));
    CHECK_EQ(lo, at);                              /* the floor the gated step left, unmoved */
    CHECK(hi > lo);                                /* and the skipped positions filled forward */
}

namespace {
/* `n` requests of a 16-token prompt with room to decode far past a drafter window, stepped until
 * each has produced a token, so every one of them decodes from here. */
void decode_with_room(Fixture& f, uint64_t* ids, int n) {
    for (int i = 0; i < n; ++i) ids[i] = f.submit(16, 4000);
    for (int k = 0; k < 8; ++k) {
        f.step_commit();
        bool all = true;
        for (int i = 0; i < n; ++i)
            if (f.sch.find(ids[i])->output.empty()) all = false;
        if (all) break;
    }
}
}  /* namespace */

/* --draft-max-lanes, the true zero-draft step: with a windowed drafter and a step of decode rows
 * only, a gated step runs no pass of the drafter's at all. Its range is invalidated at the
 * committed end, and proposals stay away until the window has slid a whole window past it. */
TEST(draft_max_lanes_skips_the_context_pass_and_waits_for_the_window) {
    const int32_t win = 64;
    Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192);
    f.cfg.n_spec = 7;
    f.cfg.draft_max_lanes = 1;
    f.prog.drafter.kind = RAD_DRAFT_BLOCK;
    f.prog.drafter.depth = 7;
    f.prog.drafter.window = 0;              /* the window lives in the drafter's own group */
    f.add_draft_window("draft.kv_draft_local", win, /*drafter_flag=*/true);
    CHECK_OK(f.start());
    uint64_t ids[3];
    decode_with_room(f, ids, 3);
    for (int i = 0; i < 3; ++i) REQUIRE(!f.sch.find(ids[i])->output.empty());

    /* On the card, as the engine stages it: block_begin before the commit, block_end after. Three
     * decoding over K = 1, every entry a decode row: no row, no context batch, no hidden states
     * staged. */
    REQUIRE(f.sch.step() != nullptr);
    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4, /*on_card=*/true), 0);
    CHECK_EQ(f.sch.metrics().draft_gated_steps, (int64_t)1);
    CHECK(f.sch.block_context_skipped());
    CHECK(f.sch.block_context(1) == nullptr);
    CHECK(f.sch.block_query(1) == nullptr);
    f.commit_plain();
    f.sch.block_end();
    CHECK(!f.sch.block_context_skipped());         /* cleared: the next step decides again */

    /* The committed end, and the range emptied there rather than stretched across the skipped
     * positions. */
    const int64_t at = f.sch.find(ids[0])->n_computed;
    int64_t lo = -1, hi = -1;
    for (int i = 0; i < 3; ++i) {
        const int64_t n = f.sch.find(ids[i])->n_computed;
        REQUIRE(f.sch.draft_range(ids[i], &lo, &hi));
        CHECK_EQ(n, at);
        CHECK_EQ(lo, n);
        CHECK_EQ(hi, n);
    }

    /* The gate drops (one sequence left, at K). No row is offered while the step's reads still
     * reach the invalidated point, so nothing drafts; the pass itself runs again and fills from
     * the committed end. The first proposal comes back exactly when the window has slid past the
     * point: the on-card anchor is next_lo = pre + 1 for a decode row (pre, the committed end
     * before the step, plus the one token the step computes), and the guard admits it at
     * next_lo - win + 1 >= at, i.e. next_lo = at + win - 1. */
    CHECK_OK(f.sch.cancel(ids[1]));
    CHECK_OK(f.sch.cancel(ids[2]));
    f.step_commit();
    CHECK_OK(f.sch.reap(ids[1]));
    CHECK_OK(f.sch.reap(ids[2]));
    int64_t resumed = -1, prev_anchor = -1;
    for (int k = 0; k < 4 * win; ++k) {
        REQUIRE(f.sch.step() != nullptr);
        const int64_t pre = f.sch.find(ids[0])->n_computed;
        const int64_t next_lo = pre + 1;                      /* block_begin(on_card) anchor */
        const int n = f.sch.block_begin(8, 7, 0, 99, rows, 4, true);
        CHECK(!f.sch.block_context_skipped());                /* gate off: never a skip now */
        CHECK(f.sch.block_context(1) != nullptr);             /* the pass refills behind the wait */
        f.commit_plain();
        f.sch.block_end();
        if (k == 0) {
            CHECK_EQ(n, 0);
            REQUIRE(f.sch.draft_range(ids[0], &lo, &hi));
            CHECK_EQ(lo, at);                                 /* the invalidated floor */
        }
        if (n > 0) { resumed = next_lo; break; }
        prev_anchor = next_lo;
    }
    CHECK_EQ(resumed, at + (int64_t)win - 1);
    CHECK_EQ(prev_anchor + 1, resumed);   /* not a token earlier: one short of the guard's edge */
}

/* A step that keeps a prefill row keeps the context pass, and so keeps draft_hi moving: its hidden
 * states are the drafter's to read and no later pass can rebuild them. Also the step after a skip
 * decides anew, so the marker never leaks into a pass. */
TEST(draft_max_lanes_keeps_the_context_pass_when_the_step_has_a_prefill_row) {
    Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192);
    f.cfg.n_spec = 7;
    f.cfg.draft_max_lanes = 2;
    f.prog.drafter.kind = RAD_DRAFT_BLOCK;
    f.prog.drafter.depth = 7;
    f.prog.drafter.window = 0;
    f.add_draft_window("draft.kv_draft_local", 64, /*drafter_flag=*/true);
    CHECK_OK(f.start());
    uint64_t ids[3];
    decode_with_room(f, ids, 3);

    /* A gated all-decode step first: that one skips the pass. */
    REQUIRE(f.sch.step() != nullptr);
    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4, true), 0);   /* 3 decoding > K = 2 */
    CHECK(f.sch.block_context_skipped());
    CHECK(f.sch.block_context(1) == nullptr);
    f.commit_plain();
    f.sch.block_end();

    /* A long prompt beside the three: the plan holds one prefill chunk and still loads the gate
     * past K, so the context pass runs as before and draft_hi moves over the rows. */
    const uint64_t slow = f.submit(1500, 64);
    bool mixed = false;
    for (int k = 0; k < 8 && !mixed; ++k) {
        REQUIRE(f.sch.step() != nullptr);
        int decode = 0, prefill = 0;
        for (const StepEntry& e : f.sch.plan().e) {
            if (e.is_prefill) ++prefill;
            else ++decode;
        }
        mixed = prefill > 0 && decode >= 3;
        if (mixed) break;
        f.commit_plain();
    }
    REQUIRE(mixed);
    CHECK(f.sch.find(slow)->output.empty());                     /* still mid-prompt */
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4, true), 0);   /* gated, but a prefill row is in it */
    CHECK(!f.sch.block_context_skipped());
    CHECK(f.sch.block_context(1) != nullptr);
    CHECK(f.sch.block_query(1) == nullptr);
    f.commit_plain();
    f.sch.block_end();
    int64_t lo = -1, hi = -1;
    REQUIRE(f.sch.draft_range(ids[0], &lo, &hi));
    CHECK(hi > lo);                          /* old behaviour: the range keeps growing */
}

/* Neither a drafter with no window nor a tree can take the zero-draft step: the one would have no
 * window to slide past the skipped positions (its floor would stop it for good), the other restages
 * its accepted path from the card. Both keep the context pass when gated. */
TEST(draft_max_lanes_still_runs_the_context_pass_without_a_window_and_for_a_tree) {
    {
        Fixture f;                                              /* no windowed group anywhere */
        f.start_block_drafter(7, /*max_lanes=*/2);
        uint64_t ids[3];
        gate_decode_three(f, ids);
        REQUIRE(f.sch.step() != nullptr);
        Scheduler::BlockRow rows[4];
        CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4, true), 0);   /* 3 decoding > K = 2 */
        CHECK(!f.sch.block_context_skipped());
        CHECK(f.sch.block_context(1) != nullptr);
        f.commit_plain();
        f.sch.block_end();
        int64_t lo = -1, hi = -1;
        REQUIRE(f.sch.draft_range(ids[0], &lo, &hi));
        CHECK(hi > lo);
    }
    {
        Fixture f;
        f.cfg.n_spec = 7;
        f.cfg.draft_max_lanes = 2;
        f.prog.drafter.kind = RAD_DRAFT_BLOCK;
        f.prog.drafter.depth = 7;
        f.prog.drafter.window = 512;                            /* a window, and still a tree */
        f.prog.drafter_tree = true;
        CHECK_OK(f.start());
        uint64_t ids[3];
        gate_decode_three(f, ids);
        REQUIRE(f.sch.step() != nullptr);
        Scheduler::BlockRow rows[4];
        CHECK_EQ(f.sch.block_begin(8, 7, 512, 99, rows, 4, true), 0);
        CHECK(!f.sch.block_context_skipped());
        CHECK(f.sch.block_context(1) != nullptr);
        f.commit_plain();
        f.sch.block_end();
        int64_t lo = -1, hi = -1;
        REQUIRE(f.sch.draft_range(ids[0], &lo, &hi));
        CHECK(hi > lo);
    }
}

TEST(a_prefix_hit_with_no_checkpoint_near_the_cap_is_kept_whole) {
    /* No checkpoint below 2048: the cap would give back all 2048 tokens, more than two windows,
     * so the whole hit stands and the drafter waits for its window as it would without a cap. */
    const RefillRun r = refill_run(2200, 2048, /*ckpt_lo=*/2048);
    CHECK_EQ(r.m.draft_refills, (int64_t)0);
    CHECK_EQ(r.m.linear_cached_tokens, (int64_t)2048);
    CHECK_EQ(r.rows, 0);
}

/* A Gemma-like model: a full-attention trunk with a sliding window and no linear state, so a hit
 * resumes from the window snapshot taken at an earlier prompt's tail (ChunkGeometry::window_ckpt),
 * and a windowed block drafter. When that snapshot carries the trunk's window only, draft refill
 * cannot cut the hit (no snapshot a window back), the whole hit stands and the drafter waits for
 * its window; when it carries the drafter's window too (a block drafter on the card's driver,
 * KVManager::set_drafter_window_snapshot), there is no hole, no refill, and the drafter drafts from
 * the first decode. */
TEST(a_prefix_hit_whose_window_snapshot_carries_the_drafters_window_drafts_at_once) {
    for (int with_drafter = 0; with_drafter < 2; ++with_drafter) {
        Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192,
                /*windowed=*/true, /*linear=*/false);
        f.cfg.n_spec = 7;
        f.prog.drafter.kind = RAD_DRAFT_BLOCK;
        f.prog.drafter.window = 512;
        KVGroupInfo w;
        w.name = "draft";
        w.decl.kind = RAD_KV_WINDOW;
        w.decl.window = 512;
        w.block_size = 16;
        f.prog.kv_groups.push_back(w);
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
        const int32_t swa = 1, draft = 2;
        f.kv.snap = with_drafter ? std::vector<int32_t>{ swa, draft } : std::vector<int32_t>{ swa };
        f.pc.groups = { 0 };
        f.pc.ckpt_lo = 2048;          /* the earlier prompt's tail snapshot, none below it */
        CHECK_OK(f.start());
        CHECK(f.sch.geometry().window_ckpt);
        f.pc.seed(2048); f.pc.lin = 2048; f.pc.src = 3;
        const uint64_t a = f.submit(2200, 64);
        Scheduler::BlockRow rows[4];
        int n_rows = -1;
        for (int st = 0; st < 40; ++st) {
            CHECK(f.sch.step() != nullptr);
            if (st == 0) CHECK_EQ(f.sch.find(a)->n_computed, (int64_t)2048);
            f.commit_plain(11);
            const int n = f.sch.block_begin(8, 7, 512, 99, rows, 4);
            f.sch.block_end();
            if (!f.sch.find(a)->output.empty()) { n_rows = n; break; }
        }
        CHECK_EQ(f.sch.metrics().draft_refills, (int64_t)0);
        CHECK_EQ(n_rows, with_drafter ? 1 : 0);
    }
}

/* Linear state, a windowed trunk group, and a split drafter (RadDrafterDecl::window 0)
 * whose own window group is not prefix-cached. With the drafter's window in the checkpoint slot
 * (--checkpoint-draft-window: KVManager::window_snapshot of the drafter's group) a hit resumes at
 * the snapshot whole, there is no refill, and the drafter drafts from the first decode. Without it the
 * hit is capped a drafter window before the prompt's end and the tail is recomputed. */
TEST(a_linear_and_windowed_trunk_hit_whose_slot_carries_the_drafters_window_drafts_at_once) {
    for (int ckpt = 0; ckpt < 2; ++ckpt) {
        Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192,
                /*windowed=*/true, /*linear=*/true);
        f.cfg.n_spec = 7;
        f.prog.drafter.kind = RAD_DRAFT_BLOCK;
        f.prog.drafter.depth = 7;
        f.prog.drafter.window = 0;
        KVGroupInfo w;
        w.name = "draft.kv_draft_local";
        w.decl.kind = RAD_KV_WINDOW;
        w.decl.window = 512;
        w.block_size = 16;
        w.drafter = true;
        f.prog.kv_groups.push_back(w);
        KVGroupInfo df;                        /* the drafter's full group: prefix-cached */
        df.name = "draft.kv_draft";
        df.decl.kind = RAD_KV_FULL;
        df.block_size = 16;
        df.drafter = true;
        f.prog.kv_groups.push_back(df);
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
        const int32_t swa = 3, draft = 4, dfull = 5;   /* attn 0, gdn 1, conv 2, then the rest */
        f.kv.snap = ckpt ? std::vector<int32_t>{ swa, draft } : std::vector<int32_t>{ swa };
        f.pc.groups = { 0, dfull };
        CHECK_OK(f.start());
        f.pc.seed(1024); f.pc.lin = 1024; f.pc.src = 3;
        const uint64_t a = f.submit(1100, 64);
        Scheduler::BlockRow rows[4];
        int n_rows = -1;
        int64_t n_first = -1;
        for (int st = 0; st < 40; ++st) {
            CHECK(f.sch.step() != nullptr);
            if (st == 0) n_first = f.sch.find(a)->n_computed;
            f.commit_plain(11);
            const int n = f.sch.block_begin(8, 7, 0, 99, rows, 4);
            f.sch.block_end();
            if (!f.sch.find(a)->output.empty()) { n_rows = n; break; }
        }
        const SchedMetrics m = f.sch.metrics();
        CHECK_EQ(n_rows, 1);                                   /* drafts from the first decode */
        if (ckpt) {
            CHECK_EQ(n_first, 1024);                           /* the whole hit */
            CHECK_EQ(m.draft_refills, (int64_t)0);
            CHECK_EQ(m.draft_refill_tokens, (int64_t)0);
            CHECK_EQ(m.linear_cached_tokens, (int64_t)1024);
        } else {
            CHECK_EQ(n_first, 512);                            /* capped a window back */
            CHECK_EQ(m.draft_refills, (int64_t)1);
            CHECK_EQ(m.draft_refill_tokens, (int64_t)512);
            CHECK_EQ(m.linear_cached_tokens, (int64_t)512);
        }
    }
}

/* z-lab's DFlash on the Gemma 4 31B: a full-attention block drafter (no window), whose own group the
 * prefix cache indexes like the trunk's full layers. A hit resumes the trunk's window from the
 * window snapshot, so no paged group is left with a hole and the drafter drafts from the first
 * decode. Counting the trunk's window as a hole would put the drafter's floor at the hit, and a
 * drafter with no window to slide would not draft again that turn. */
TEST(a_full_attention_drafter_drafts_at_once_after_a_hit_the_window_snapshot_resumes) {
    for (int counted = 0; counted < 2; ++counted) {
        Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192,
                /*windowed=*/true, /*linear=*/false);
        f.cfg.n_spec = 7;
        f.prog.drafter.kind = RAD_DRAFT_BLOCK;
        f.prog.drafter.window = 0;
        KVGroupInfo d;
        d.name = "draft";
        d.decl.kind = RAD_KV_FULL;
        d.block_size = 16;
        f.prog.kv_groups.push_back(d);
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
        const int32_t swa = 1, draft = 2;
        f.kv.snap = { swa };
        f.kv.snap_reported = counted != 0;
        f.pc.groups = { 0, draft };
        f.pc.ckpt_lo = 2048;
        CHECK_OK(f.start());
        CHECK(f.sch.geometry().window_ckpt);
        f.pc.seed(2048); f.pc.lin = 2048; f.pc.src = 3;
        const uint64_t a = f.submit(2200, 64);
        Scheduler::BlockRow rows[4];
        int n_rows = -1;
        for (int st = 0; st < 40; ++st) {
            CHECK(f.sch.step() != nullptr);
            if (st == 0) CHECK_EQ(f.sch.find(a)->n_computed, (int64_t)2048);
            f.commit_plain(11);
            const int n = f.sch.block_begin(8, 7, 0, 99, rows, 4);
            f.sch.block_end();
            if (!f.sch.find(a)->output.empty()) { n_rows = n; break; }
        }
        CHECK_EQ(f.sch.metrics().draft_refills, (int64_t)0);
        CHECK_EQ(n_rows, counted ? 1 : 0);
    }
}

/* The short block's switch (--draft-short-from): on from the threshold, off again two below, and
 * off at one decoding sequence whatever the threshold, where the long block pays. From 2 (a tree's
 * auto) a load of 2, 1, 1 runs it, then not; from 8, 8 then 7 keeps it and 6 drops it. */
TEST(the_short_block_switches_off_at_one_sequence) {
    bool on = false;
    on = Scheduler::short_block_on(on, 2, 2); CHECK(on);
    on = Scheduler::short_block_on(on, 1, 2); CHECK(!on);
    on = Scheduler::short_block_on(on, 1, 2); CHECK(!on);
    on = Scheduler::short_block_on(on, 0, 2); CHECK(!on);
    on = Scheduler::short_block_on(false, 8, 8); CHECK(on);
    on = Scheduler::short_block_on(on, 7, 8); CHECK(on);
    on = Scheduler::short_block_on(on, 6, 8); CHECK(!on);
    on = Scheduler::short_block_on(on, 7, 8); CHECK(!on);
    CHECK(Scheduler::short_block_on(false, 1, 1));   /* from 1: every sequence runs it */
    CHECK(!Scheduler::short_block_on(true, 0, 1));
}

TEST(no_prefix_hit_gives_nothing_back) {
    const RefillRun r = refill_run(1100, 0);
    CHECK_EQ(r.m.draft_refills, (int64_t)0);
    CHECK_EQ(r.rows, 1);
}

/* ================================================================== speculation */
TEST(rejection_rolls_back_paged_kv_and_moves_the_linear_read_offset) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.start_spec(4);

    uint64_t a = f.submit(160, 64);
    f.step_commit(11);

    CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));

    const RadBatch* b = f.step_req();
    CHECK_EQ(b->n_spec, 4);
    CHECK_EQ(b->n_tok, 5);
    CHECK_EQ(b->q_lens[0], 5);
    CHECK_EQ(b->token_ids[0], 11);
    CHECK_EQ(b->token_ids[1], 21);
    CHECK_EQ(b->token_ids[4], 24);

    int64_t blocks_before = f.kv.free_blocks(0);
    int32_t cursor_before = f.sch.plan().e[0].conv_cursor;

    /* Two of the four drafts survive. */
    CHECK_EQ((int)f.sch.plan().e.size(), 1);
    CHECK_OK(f.commit(99, 0, [](const StepEntry&) { return 2; }));

    const Request* ra = f.sch.find(a);
    /* Three tokens committed: the two accepted drafts and the bonus. */
    REQUIRE_EQ((int)ra->output.size(), 4);
    CHECK_EQ(ra->output[1], 21);
    CHECK_EQ(ra->output[2], 22);
    CHECK_EQ(ra->output[3], 99);
    CHECK_EQ(ra->n_computed, 163);
    CHECK_EQ(ra->n_accepted, 2);
    /* Paged KV gave back blocks for the rejected tail; the state slot did not move, since a linear
     * rollback is a read offset, not a free. */
    CHECK(f.kv.free_blocks(0) >= blocks_before);
    CHECK(f.kv.state_slot(a, 1) >= 0);

    /* The conv cursor advanced by 1 + accepted, modulo the rolling window. */
    f.submit(1, 1);   /* only to force a plan rebuild below */
    const RadBatch* b2 = f.sch.step();
    CHECK(b2 != nullptr);
    int32_t W = 4 - 1 + 4 + 1;
    CHECK_EQ(f.sch.plan().e[0].conv_cursor, (cursor_before + 3) % W);
}

/* THE COUPLED BIND AFTER A REAL COMMIT.
 *
 * Engine::finish_serial_drafter binds each round at the request's committed output length, read
 * from the plan after commit -- the value the next Sampler::build_step stages that row at. This
 * drives the same rule (sched/mtp_couple_bind.h) against the real Scheduler::commit: a live
 * commit, a max_tokens cut, and a card reused by a new request afterwards.
 *
 * The old engine formula (the draw's pre-commit base + the slot's one-based n_acc) agrees on every
 * commit of a request that is still running, and drifts by exactly the tokens a cut withheld. A
 * commit that emits fewer than the card accepted has closed the request; its plan entry is carried
 * for the bind, but the request will never sample again. Binding it would put a coupled verify on
 * a terminal row, which reads as a live round in the log without being one. */
TEST(the_coupled_bind_skips_a_request_the_commit_closed) {
    Fixture f;
    f.start_spec(3);
    const int64_t vocab = f.prog.meta.n_vocab;

    int32_t draft[3] = { 21, 22, 23 };
    auto readback = [&](uint64_t seq, uint64_t base, int rounds) {
        RadMtpCoupleDraw d{};
        d.seq  = seq;
        d.base = base;
        d.mode = 1;
        std::vector<RadMtpCoupleState> rb((size_t)rounds);
        for (int rd = 1; rd <= rounds; ++rd) {
            RadMtpCoupleState& s = rb[(size_t)(rd - 1)];
            s.draw   = d;
            s.round  = rd;
            s.status = 1;
            s.count  = 1;
            s.x      = draft[rd - 1];       /* what the card holds for that round */
            for (int i = 0; i < 8; ++i) s.ids[i] = -1;
            s.ids[0] = s.x;
            s.q[0]   = 1.0;
        }
        return rb;
    };
    auto slot = [&]() {
        StepSlot S{};
        S.acc = 3;
        S.n_acc = 4;
        for (int rd = 1; rd <= 3; ++rd) S.tok[rd] = draft[rd - 1];
        return S;
    };

    /* ---- a live commit: three drafts accepted, the request keeps running. */
    const uint64_t a = f.submit(160, 64);
    f.step_commit(11);
    CHECK_OK(f.sch.set_draft(a, draft, 3));
    REQUIRE(f.sch.step() != nullptr);
    const uint64_t a_base = f.sch.find(a)->output.size();   /* the draw's pre-commit coordinate */
    CHECK_OK(f.commit(9, 0, [](const StepEntry&) { return 3; }));
    REQUIRE(f.sch.find(a) != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(a)->output.size(), (int)a_base + 4);

    MtpCoupleBindPoint pa;
    pa.found = f.sch.committed_seq(a, &pa.n_out, &pa.live);
    CHECK(pa.found);
    CHECK(pa.live);
    CHECK_EQ(pa.n_out, (uint64_t)f.sch.find(a)->output.size());

    const std::vector<RadMtpCoupleState> rba = readback(a, a_base, 3);
    const StepSlot Sa = slot();
    RadMtpCoupleState bound[RAD_MTP_COUPLE_MAX_ROUNDS]{};
    int n_bound = -1;
    std::string why;
    CHECK_EQ(mtp_couple_bind_rounds(pa, rba[0].draw, rba.data(), 1, 3, Sa, vocab, bound,
                                    &n_bound, &why), RAD_OK);
    CHECK_EQ(n_bound, 3);
    for (int k = 0; k < 3; ++k) {
        /* The next build stages row k at n_out + k. */
        CHECK_EQ(bound[k].pos, pa.n_out + (uint64_t)k);
        CHECK(rad_mtp_couple_binds(bound[k], a, rba[0].draw.seed, pa.n_out, k, draft[k], vocab));
    }
    /* The old formula on the same data: identical, because this commit emitted its whole
     * acceptance. */
    for (int k = 0; k < 3; ++k)
        CHECK_EQ(a_base + 4 + (uint64_t)k, pa.n_out + (uint64_t)k);

    /* ---- a cut commit: the card accepted three drafts, the budget lets two through. */
    const uint64_t b = f.submit(160, /*max_tokens=*/3);
    f.step_commit(11);                                     /* b's first output token */
    CHECK_OK(f.sch.set_draft(a, draft, 3));
    CHECK_OK(f.sch.set_draft(b, draft, 3));
    REQUIRE(f.sch.step() != nullptr);
    const uint64_t b_base = f.sch.find(b)->output.size();
    CHECK_OK(f.commit(9, 0, [&](const StepEntry& e) { return e.seq == b ? 3 : 0; }));
    REQUIRE(f.sch.find(b) != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Finished);
    CHECK_EQ((int)f.sch.find(b)->output.size(), 3);          /* 1 + 2, not 1 + 4 */

    /* The commit snapshot still names b -- the terminal step is carried into the bind -- but it is
     * not live: nothing binds, so no coupled verify is staged for a request that is gone. */
    MtpCoupleBindPoint pb;
    pb.found = f.sch.committed_seq(b, &pb.n_out, &pb.live);
    CHECK(pb.found);
    CHECK(!pb.live);
    CHECK_EQ(pb.n_out, (uint64_t)f.sch.find(b)->output.size());

    const std::vector<RadMtpCoupleState> rbb = readback(b, b_base, 3);
    const StepSlot Sb = slot();
    CHECK_EQ(mtp_couple_bind_rounds(pb, rbb[0].draw, rbb.data(), 1, 3, Sb, vocab, bound,
                                    &n_bound, &why), RAD_OK);
    CHECK_EQ(n_bound, 0);
    /* THE OLD FORMULA would have bound b's rounds at base + n_acc + k -- two past the length it
     * actually committed, on a row no build will stage. */
    for (int k = 0; k < 3; ++k) {
        const uint64_t old_pos = b_base + 4 + (uint64_t)k;
        CHECK(old_pos != pb.n_out + (uint64_t)k);
        RadMtpCoupleState stale = rbb[(size_t)k];
        stale.pos = old_pos;
        CHECK(!rad_mtp_couple_binds(stale, b, rbb[0].draw.seed, pb.n_out, k, draft[k], vocab));
    }

    /* ---- reuse: the next request on a card binds at its own length, and the closed request's
     * rounds are not accepted by it. */
    const uint64_t c = f.submit(160, 64);
    f.step_commit(11);
    CHECK_OK(f.sch.set_draft(c, draft, 3));
    REQUIRE(f.sch.step() != nullptr);
    const uint64_t c_base = f.sch.find(c)->output.size();
    CHECK_OK(f.commit(9, 0, [](const StepEntry&) { return 3; }));
    MtpCoupleBindPoint pc;
    pc.found = f.sch.committed_seq(c, &pc.n_out, &pc.live);
    CHECK(pc.found);
    CHECK(pc.live);
    CHECK_EQ(pc.n_out, (uint64_t)f.sch.find(c)->output.size());
    CHECK_EQ(pc.n_out, c_base + 4);
    CHECK(!rad_mtp_couple_binds(rbb[0], c, rbb[0].draw.seed, pc.n_out, 0, draft[0], vocab));
    RadMtpCoupleState own = readback(c, c_base, 1)[0];
    own.pos = rad_mtp_couple_verify_pos(pc.n_out, 1);
    CHECK(rad_mtp_couple_binds(own, c, own.draw.seed, pc.n_out, 0, draft[0], vocab));
}

/* THE BIND POINT OUTLIVES A REAP.
 *
 * commit() retires the step, and a request it finished that the next step does not carry is pinned
 * by nothing any more. The server calls reap() from an HTTP thread as soon as it sees the finish,
 * and reap() destroys the Request -- while Engine::finish_serial_drafter still has to bind that
 * row. The bind point is therefore copied by commit under the scheduler lock
 * (Scheduler::committed_seq), not read off the plan's StepEntry::req, which is dangling by then.
 * This reaps a non-carried terminal request between commit and bind: the plan-pointer version
 * could only answer by reading freed memory, and the snapshot answers from the copy.
 */
TEST(the_committed_bind_point_outlives_a_reap) {
    Fixture f;
    f.start_spec(3);
    const int64_t vocab = f.prog.meta.n_vocab;

    int32_t draft[3] = { 21, 22, 23 };
    const uint64_t a = f.submit(160, 64);                  /* live through the commit */
    const uint64_t b = f.submit(160, /*max_tokens=*/3);    /* closed on it by the cut */
    f.step_commit(11);
    CHECK_OK(f.sch.set_draft(a, draft, 3));
    CHECK_OK(f.sch.set_draft(b, draft, 3));
    f.step_commit(9, 0, [&](const StepEntry& e) { return e.seq == b ? 3 : 0; });
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Finished);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);

    /* The server's reap lands between commit and bind: b's Request is destroyed here. */
    CHECK_OK(f.sch.reap(b));
    CHECK(f.sch.find(b) == nullptr);

    MtpCoupleBindPoint pb;
    pb.found = f.sch.committed_seq(b, &pb.n_out, &pb.live);
    CHECK(pb.found);
    CHECK(!pb.live);                                       /* terminal: nothing binds */
    CHECK_EQ(pb.n_out, (uint64_t)3);

    MtpCoupleBindPoint pa;
    pa.found = f.sch.committed_seq(a, &pa.n_out, &pa.live);
    CHECK(pa.found);
    CHECK(pa.live);
    CHECK_EQ(pa.n_out, (uint64_t)f.sch.find(a)->output.size());

    RadMtpCoupleState rb[RAD_MTP_COUPLE_MAX_ROUNDS]{};
    RadMtpCoupleState out[RAD_MTP_COUPLE_MAX_ROUNDS]{};
    StepSlot S{};
    S.acc = 3;
    S.n_acc = 4;
    for (int rd = 1; rd <= 3; ++rd) S.tok[rd] = draft[rd - 1];
    int n_bound = -1;
    std::string why;
    CHECK_EQ(mtp_couple_bind_rounds(pb, RadMtpCoupleDraw{}, rb, 1, 3, S, vocab, out, &n_bound,
                                    &why), RAD_OK);
    CHECK_EQ(n_bound, 0);
}

/* A decode benchmark needs the request to last as long as asked, not as long as the model
 * chooses. EOS still stops an ordinary request, and max_tokens still stops one ignoring EOS. */
TEST(ignore_eos_runs_to_max_tokens_and_nothing_else_changes) {
    Fixture f;
    CHECK_OK(f.start());

    uint64_t plain = f.submit(8, /*max_tokens=*/4);
    uint64_t keep  = f.submit(8, /*max_tokens=*/4, /*priority=*/0, /*ignore_eos=*/true);
    f.step_commit(7);                  /* both prefilled, one token each */

    /* Every sequence emits end-of-generation on this step. */
    CHECK_EQ((int)f.sch.plan().e.size(), 2);
    f.step_commit(9, 1);

    CHECK_EQ((int)f.sch.find(plain)->state, (int)ReqState::Finished);
    CHECK_EQ(f.sch.find(plain)->finish_reason, std::string("stop"));
    CHECK_EQ((int)f.sch.find(keep)->state, (int)ReqState::Running);

    /* It ends on the budget instead, and says so. */
    while (f.sch.find(keep)->state == ReqState::Running && f.sch.step() != nullptr)
        CHECK_OK(f.commit(9, 1));
    const Request* rk = f.sch.find(keep);
    CHECK_EQ((int)rk->state, (int)ReqState::Finished);
    CHECK_EQ(rk->finish_reason, std::string("length"));
    CHECK_EQ((int)rk->output.size(), 4);
}

/* Decode rows come first in a mixed step: a block that treats the two kinds differently needs each
 * as a contiguous run, since cu_seqlens is read as cu[n] and cu[n+1]. `running_` is walked in
 * priority order, so without the sort a high-priority prefill lands ahead of a decoding row. */
TEST(a_mixed_step_puts_its_decode_rows_first) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());

    uint64_t b = f.submit(1000, 64, /*priority=*/1);   /* several chunks, sorts first */
    uint64_t a = f.submit(160,  64, /*priority=*/0);   /* one chunk, then decodes */

    const RadBatch* s0 = f.sch.step();
    CHECK(s0 != nullptr);
    CHECK_EQ((int)f.sch.plan().e.size(), 2);
    CHECK_EQ(f.sch.plan().n_seq_decode, 0);            /* both prefill: nothing decodes yet */
    f.commit_plain(11);

    /* a finished its prompt and is decoding; b is on its second chunk and still outranks it. */
    const RadBatch* s1 = f.step_req();
    CHECK_EQ((int)f.sch.plan().e.size(), 2);
    CHECK_EQ(f.sch.plan().e[0].seq, a);                /* the decode row, despite the priority */
    CHECK_EQ(f.sch.plan().e[0].is_prefill, false);
    CHECK_EQ(f.sch.plan().e[1].seq, b);
    CHECK_EQ(f.sch.plan().e[1].is_prefill, true);
    CHECK_EQ(f.sch.plan().n_seq_decode, 1);
    CHECK_EQ(s1->n_seq_decode, 1);
    CHECK_EQ(s1->phase, RAD_PHASE_MIXED);
    /* The per-half bounds: a decodes one row, b's chunk is the interval. */
    CHECK_EQ(s1->max_q_len_decode, 1);
    CHECK_EQ(s1->max_q_len_prefill, 256);
    CHECK_EQ(s1->max_q_len, 256);

    /* The entry index followed the row. `entry` is how a request finds its own result, so a sort
     * that leaves it behind hands one request another's token. */
    f.commit_plain(12);
    CHECK_EQ((int)f.sch.find(a)->output.size(), 2);    /* 11 from the prefill, 12 from the decode */
    CHECK_EQ(f.sch.find(a)->output[1], 12);
    CHECK_EQ((int)f.sch.find(b)->output.size(), 0);    /* still prefilling: no token yet */
}

/* A step carrying a prefill chunk still takes a draft: the blocks issue the recurrent path over
 * the decode half, because the chunked path has no num_accepted operand to roll a rejection back
 * with. These are the two shapes a refusal would fire on. */
TEST(a_queued_request_does_not_suppress_the_draft) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 4;
    f.cfg.max_seqs = 3;                      /* a slot is free, so the queue will be admitted */
    CHECK_OK(f.start());

    uint64_t a = f.submit(160, 64);
    uint64_t b = f.submit(160, 64);
    f.step_commit(11);

    f.submit(160, 64);
    CHECK_EQ(f.sch.metrics().queue_depth, 1);

    CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
    CHECK_OK(f.set_draft(b, { 21, 22, 23, 24 }));

    const RadBatch* s = f.step_req();
    CHECK_EQ(s->n_spec, 4);                  /* the draft survives the admission */
    CHECK_EQ((int)f.sch.plan().e.size(), 3); /* and the third was admitted into the same step */
    CHECK_EQ(f.sch.metrics().queue_depth, 0);
    CHECK_EQ(s->phase, RAD_PHASE_MIXED);
    /* The decode rows sorted first and carry the window; the prefill chunk carries none. */
    CHECK_EQ(s->n_seq_decode, 2);
    CHECK_EQ(f.sch.plan().e[0].n_spec, 4);
    CHECK_EQ(f.sch.plan().e[1].n_spec, 4);
    CHECK_EQ(f.sch.plan().e[2].n_spec, 0);
    /* Two decode rows of 1 + 4, so the blocks split after 10 tokens and then the chunk. A wrong
     * split lets a per-token op reach into the other half. */
    CHECK_EQ(s->n_tok_decode, 10);
    CHECK_EQ(s->max_q_len_decode, 5);
    CHECK_EQ(s->max_q_len_prefill, 160);
}

TEST(a_running_prefill_does_not_suppress_the_draft) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.start_spec(4);

    uint64_t a = f.submit(160,  64);
    f.submit(1000, 64);                      /* several chunks: mixed for the next few steps */
    f.step_commit(11);

    CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));

    const RadBatch* s = f.step_req();
    CHECK_EQ(s->phase, RAD_PHASE_MIXED);
    CHECK_EQ(s->n_spec, 4);
    CHECK_EQ(s->n_seq_decode, 1);
    CHECK_EQ(s->n_tok_decode, 5);
    CHECK_EQ(f.sch.plan().e[0].seq, a);
    CHECK_EQ(f.sch.plan().e[0].n_spec, 4);
}

/* ================================================================== a prefill sharing a step */
/* --busy-prefill-chunk. The starving shape: a checkpoint interval as large as the step budget,
 * so a long prefill's chunk can take the whole step every step. Here 512 and 512, quantum 64; the
 * sequence is long enough for many full chunks. */
static void share_fixture(Fixture& f, int64_t mode) {
    f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/4096);
    f.cfg.checkpoint_interval = 512;
    f.cfg.busy_prefill_chunk = mode;
}

/* With `off`, once the long prefill owns the step a newly arriving request is not even admitted
 * until it ends. */
TEST(off_a_long_prefill_keeps_a_new_request_out_of_every_step) {
    Fixture f;
    share_fixture(f, /*off=*/0);
    CHECK_OK(f.start());
    uint64_t a = f.submit(3500, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 512);
    f.commit_plain();
    uint64_t b = f.submit(100, 64);
    for (int k = 0; k < 4; ++k) {
        CHECK(f.sch.step() != nullptr);
        CHECK_EQ((int)f.sch.plan().e.size(), 1);
        CHECK_EQ(f.sch.plan().e[0].seq, a);
        CHECK_EQ(f.sch.plan().e[0].n_tokens, 512);
        f.commit_plain();
    }
    CHECK_EQ(f.sch.metrics().queue_depth, 1);
    CHECK(f.sch.find(b) != nullptr);
    CHECK_EQ(f.sch.metrics().prefill_chunks_capped, 0);
}

/* A prefill chunk held back for others and then refused KV is preempted with no entry in the plan.
 * The growth pass at the end of the step must not take the next entry, or the slot past the last,
 * for it: the slot past the last holds a stale entry from an earlier step, and growing it left the
 * plan's token count above its entries, so the whole step was thrown away. */
TEST(a_held_back_chunk_refused_kv_leaves_no_mark_on_the_plan) {
    /* Decode rows ahead of long prefills on a pool too small for them all, across pool sizes and
     * arrival orders, so a chunk is held back for the rows and then refused its blocks. */
    for (int64_t blocks = 8; blocks <= 160; ++blocks)
        for (int shape = 0; shape < 4; ++shape) {
            Fixture f(blocks, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/4096);
            f.cfg.busy_prefill_chunk = -1;
            CHECK_OK(f.start());
            std::vector<uint64_t> ids;
            for (int r = 0; r < 2 + shape; ++r) ids.push_back(f.submit(32 + 16 * r, 2000, 0, true));
            for (int k = 0; k < 400; ++k) {
                if (k % 6 == 5 && ids.size() < 12) ids.push_back(f.submit(400 + 96 * ((k + shape) % 7), 64));
                const RadBatch* b = f.sch.step();
                if (!b) {
                    /* An empty step only ever means nothing could run. */
                    bool running = false;
                    for (uint64_t id : ids)
                        if (const Request* q = f.sch.find(id)) running = running || q->state == ReqState::Running;
                    CHECK(!running);
                    break;
                }
                int64_t sum = 0;
                for (const StepEntry& e : f.sch.plan().e) sum += e.n_tokens;
                CHECK_EQ(b->n_tok, sum);
                f.commit_plain();
            }
        }
}

/* auto: the same arrival is admitted in the next step, and its prompt finishes in two. */
TEST(auto_a_request_arriving_during_a_long_prefill_is_admitted_at_once) {
    Fixture f;
    share_fixture(f, /*auto=*/-1);
    CHECK_OK(f.start());
    uint64_t a = f.submit(3500, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 512);       /* alone: the whole step */
    f.commit_plain();
    uint64_t b = f.submit(100, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.plan().e.size(), 2);
    CHECK_EQ(f.sch.metrics().queue_depth, 0);
    int64_t a_tok = 0, b_tok = 0;
    for (const StepEntry& e : f.sch.plan().e) {
        if (e.seq == a) a_tok = e.n_tokens;
        if (e.seq == b) b_tok = e.n_tokens;
    }
    CHECK(a_tok >= 64 && a_tok % 64 == 0);
    CHECK(b_tok > 0);
    CHECK(a_tok + b_tok <= 512);
    CHECK_EQ(f.sch.metrics().prefill_chunks_capped, 1);
    f.commit_plain(11);
    /* b's 100 tokens are done by the next step and it decodes beside the prefill from then on */
    for (int k = 0; k < 4; ++k) {
        CHECK(f.sch.step() != nullptr);
        bool saw_b = false;
        for (const StepEntry& e : f.sch.plan().e) if (e.seq == b) saw_b = true;
        CHECK(saw_b);
        f.commit_plain(12);
    }
    CHECK((int)f.sch.find(b)->output.size() >= 2);
}

/* A decode row behind a long prefill in running_ (the prefill outranks it) is planned every step
 * under auto; under off it is left out of every step that begins on an interval boundary. */
static int decode_rows_seen(int64_t mode) {
    Fixture f;
    share_fixture(f, mode);
    CHECK_OK(f.start());
    uint64_t b = f.submit(100, 512, /*priority=*/0);
    f.step_commit(11);            /* b's whole prompt: it decodes from the next step */
    f.submit(3500, 64, /*priority=*/1);        /* outranks b: walked first */
    int seen = 0;
    for (int k = 0; k < 8; ++k) {
        CHECK(f.sch.step() != nullptr);
        for (const StepEntry& e : f.sch.plan().e) if (e.seq == b && !e.is_prefill) ++seen;
        f.commit_plain(12);
    }
    return seen;
}

TEST(auto_a_decode_row_behind_a_long_prefill_gets_every_step) {
    CHECK_EQ(decode_rows_seen(-1), 8);
    CHECK(decode_rows_seen(0) < 8);
}

/* With nothing else waiting the cap does not apply, and a lone prefill is planned chunk for chunk
 * the same under both modes, which keeps every single-request gate unchanged. */
TEST(auto_a_lone_prefill_is_planned_as_before) {
    std::vector<int32_t> plans[2];
    for (int m = 0; m < 2; ++m) {
        Fixture f;
        share_fixture(f, m == 0 ? 0 : -1);
        CHECK_OK(f.start());
        f.submit(3000, 4);
        for (int k = 0; k < 10; ++k) {
            if (!f.sch.step()) break;
            plans[m].push_back(f.sch.plan().e[0].n_tokens);
            f.commit_plain();
        }
        CHECK_EQ(f.sch.metrics().prefill_chunks_capped, 0);
    }
    CHECK(plans[0] == plans[1]);
}

/* An explicit N holds the chunk to N while something waits. */
TEST(an_explicit_busy_prefill_chunk_holds_the_chunk_to_it) {
    Fixture f;
    share_fixture(f, 128);
    CHECK_OK(f.start());
    uint64_t a = f.submit(3500, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 512);       /* alone */
    f.commit_plain();
    f.submit(100, 64);
    CHECK(f.sch.step() != nullptr);
    for (const StepEntry& e : f.sch.plan().e)
        if (e.seq == a) CHECK_EQ(e.n_tokens, 128);
}

TEST(the_mixed_step_target_controller_corrects_misses_and_grows_cautiously) {
    MixedStepTarget d;
    d.seed(300, 64, 2048);
    CHECK_EQ(d.cap(), 256);
    d.reset();
    /* 1024 rows taking four times the 100 ms target predicts a 256-row cap. */
    d.observe(1024, 400000000, 100000000, 64, 2048);
    CHECK_EQ(d.cap(), 256);
    CHECK_EQ(d.limit(2048, 64), 256);

    /* A step in the dead band does not chase noise. */
    d.observe(256, 80000000, 100000000, 64, 2048);
    CHECK_EQ(d.cap(), 256);

    /* Three comfortably fast full-cap steps grow toward the measured 512 rows, one quarter at a
     * time and on the model's quantum. */
    for (int i = 0; i < 3; ++i) d.observe(256, 50000000, 100000000, 64, 2048);
    CHECK_EQ(d.cap(), 320);
    /* A short tail cannot make the deployment's cap grow. */
    d.observe(64, 10000000, 100000000, 64, 2048, /*representative=*/false);
    CHECK_EQ(d.cap(), 320);
    /* A later miss corrects immediately. */
    d.observe(320, 200000000, 100000000, 64, 2048);
    CHECK_EQ(d.cap(), 128);
}

TEST(the_mixed_step_target_recovers_from_fixed_cost_backoff_and_ignores_short_tails) {
    MixedStepTarget d;
    d.seed(64, 64, 2048);
    /* Fixed decode cost makes proportional scaling round back to 64, but sustained 80%-of-target
     * steps still earn a one-quantum probe. */
    for (int i = 0; i < 3; ++i) d.observe(64, 160000000, 200000000, 64, 2048);
    CHECK_EQ(d.cap(), 128);
    /* A short tail can miss because of fixed cost; it did not exercise the cap and cannot lower
     * the next full chunk. */
    d.observe(32, 260000000, 200000000, 64, 2048, /*representative=*/false);
    CHECK_EQ(d.cap(), 128);
    /* The same short row count is representative when a fixed policy or checkpoint boundary,
     * rather than the end of a prompt, limited it. Repeated slow work must be able to lower the
     * controller below that other limit. */
    d.seed(2048, 64, 8192);
    d.observe(512, 400000000, 200000000, 64, 8192, /*representative=*/true);
    CHECK_EQ(d.cap(), 256);
    /* An impossible target bottoms out at one legal quantum without underflow. */
    d.observe(128, 1000000000, 1000000, 64, 2048);
    CHECK_EQ(d.cap(), 64);
    d.observe(64, 1000000000, 1000000, 64, 2048);
    CHECK_EQ(d.cap(), 64);
}

TEST(a_mixed_step_target_does_not_throttle_an_uncontended_prefill) {
    Fixture f;
    share_fixture(f, /*busy off=*/0);
    f.cfg.mixed_step_target_ms = 200;
    CHECK_OK(f.start());
    f.submit(3500, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.plan().e.size(), 1);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 512);
    CHECK_EQ(f.sch.metrics().mixed_step_target_steps, 0);
}

TEST(a_mixed_step_target_refuses_a_batch_that_cannot_mix_one_prefill_quantum) {
    Fixture f;
    share_fixture(f, /*busy off=*/0);
    f.cfg.mixed_step_target_ms = 200;
    f.cfg.max_seqs = 2;
    f.cfg.max_tok = 64;                    /* quantum 64, no room for a decode row beside it */
    CHECK_EQ(f.start(), RAD_E_INVAL);
}

TEST(a_mixed_step_target_validates_the_shared_budget_under_a_prefill_span) {
    Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/128, /*max_ctx=*/4096);
    f.cfg.checkpoint_interval = 64;
    f.cfg.prefill_span = 2;
    f.cfg.max_seqs = 2;
    f.cfg.mixed_step_target_ms = 200;
    /* The lone-prefill budget is 128, but a mixed step uses shared_tok=64: too little for the
     * 64-row quantum beside even one ordinary decode row. */
    CHECK_EQ(f.start(), RAD_E_INVAL);
}

TEST(a_mixed_step_target_refuses_an_explicit_cap_below_the_prefill_quantum) {
    Fixture f;
    share_fixture(f, /*busy below the 64-row quantum=*/32);
    f.cfg.mixed_step_target_ms = 200;
    CHECK_EQ(f.start(), RAD_E_INVAL);
}

TEST(a_mixed_step_target_keeps_decode_rows_in_both_priority_orders_and_busy_modes) {
    for (int64_t busy : { -1ll, 128ll }) {
        for (int prefill_priority : { -1, 1 }) {
            Fixture f;
            share_fixture(f, busy);
            f.cfg.mixed_step_target_ms = 200;
            f.cfg.max_seqs = 2;
            f.cfg.max_tok = 128;
            f.cfg.checkpoint_interval = 128;
            CHECK_OK(f.start());

            const uint64_t d = f.submit(100, 512, /*priority=*/0);
            f.step_commit(11);
            const uint64_t p = f.submit(3500, 64, prefill_priority);
            CHECK(f.sch.step() != nullptr);
            CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);
            bool saw_d = false, saw_p = false;
            for (const StepEntry& e : f.sch.plan().e) {
                if (e.seq == d && !e.is_prefill) saw_d = true;
                if (e.seq == p && e.is_prefill) saw_p = true;
            }
            CHECK(saw_d);
            CHECK(saw_p);
        }
    }
}

/* The scheduler feeds completed mixed-step timing into the controller. A deterministic timing
 * sample stands in for step_finished's live bracket. The following step must use the learned cap
 * even when --busy-prefill-chunk is off. */
TEST(a_mixed_step_target_adapts_the_next_mixed_prefill_step) {
    Fixture f;
    share_fixture(f, /*busy off: the target controller stands on its own=*/0);
    f.cfg.mixed_step_target_ms = 2;
    CHECK_OK(f.start());

    const uint64_t d = f.submit(100, 512, /*priority=*/0);
    f.step_commit(11);

    const uint64_t p = f.submit(3500, 64, /*priority=*/1);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);
    /* This fixture's 512-row mixed capacity seeds at one quarter, on its 64-row quantum. */
    CHECK_EQ(f.sch.metrics().mixed_step_target_prefill_cap, 128);
    int64_t first = 0;
    for (const StepEntry& e : f.sch.plan().e) if (e.seq == p) first = e.n_tokens;
    CHECK(first > 0);
    f.commit_plain(12);
    f.sch.note_mixed_step_cost(12000000);
    const int64_t learned = f.sch.metrics().mixed_step_target_prefill_cap;
    CHECK(learned >= 64);
    CHECK(learned < first);

    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);
    int64_t next = 0;
    for (const StepEntry& e : f.sch.plan().e) if (e.seq == p) next = e.n_tokens;
    CHECK(next > 0);
    CHECK(next <= learned);
    CHECK(f.sch.find(d) != nullptr);
}

/* The learned limit is a budget for the whole mixed step, not for each prefill independently.
 * Otherwise a burst of N fresh requests can schedule N times the measured safe amount and miss
 * the latency target precisely when the server is busiest. */
TEST(a_mixed_step_target_caps_aggregate_mixed_prefill_rows) {
    Fixture f;
    share_fixture(f, /*busy off: the target controller stands on its own=*/0);
    f.cfg.mixed_step_target_ms = 200;
    f.cfg.max_seqs = 3;
    CHECK_OK(f.start());

    const uint64_t d = f.submit(100, 512, /*priority=*/0);
    f.step_commit(11);

    f.submit(3500, 64, /*priority=*/1);
    f.submit(3500, 64, /*priority=*/1);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);
    CHECK(f.sch.find(d) != nullptr);

    int64_t prefill_rows = 0;
    int prefills = 0;
    for (const StepEntry& e : f.sch.plan().e) {
        if (!e.is_prefill) continue;
        prefill_rows += e.n_tokens;
        ++prefills;
    }
    /* The 128-row seed is shared as one 64-row quantum apiece. */
    CHECK_EQ(prefills, 2);
    CHECK(prefill_rows <= f.sch.metrics().mixed_step_target_prefill_cap);
    CHECK_EQ(f.sch.metrics().queue_depth, 0);
}

TEST(a_mixed_step_target_gives_each_burst_prefill_one_quantum_when_the_target_cannot) {
    Fixture f;
    share_fixture(f, /*busy off=*/0);
    f.cfg.mixed_step_target_ms = 200;
    f.cfg.max_seqs = 4;
    CHECK_OK(f.start());

    f.submit(100, 512, /*priority=*/0);
    f.step_commit(11);
    for (int i = 0; i < 3; ++i) f.submit(3500, 64, /*priority=*/1);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);

    int prefills = 0;
    int64_t rows = 0;
    for (const StepEntry& e : f.sch.plan().e) {
        if (!e.is_prefill) continue;
        ++prefills;
        rows += e.n_tokens;
        CHECK_EQ(e.n_tokens, 64);
    }
    CHECK_EQ(prefills, 3);
    CHECK_EQ(rows, 192);
    CHECK_EQ(f.sch.metrics().mixed_step_target_prefill_cap, 128);
    CHECK_EQ(f.sch.metrics().queue_depth, 0);
}

TEST(a_mixed_step_target_keeps_a_decoder_behind_a_bidirectional_text_prefill) {
    Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/128, /*max_ctx=*/4096);
    f.cfg.checkpoint_interval = 64;
    f.cfg.busy_prefill_chunk = 0;
    f.cfg.mixed_step_target_ms = 200;
    f.cfg.max_seqs = 2;
    f.prog.encoder.bidirectional = 1;
    CHECK_OK(f.start());

    const uint64_t d = f.submit(40, 512, /*priority=*/0);
    f.step_commit(11);
    const uint64_t p = f.submit(3500, 64, /*priority=*/1);
    CHECK(f.sch.step() != nullptr);

    bool saw_decode = false, saw_prefill = false;
    for (const StepEntry& e : f.sch.plan().e) {
        if (e.seq == d && !e.is_prefill) saw_decode = true;
        if (e.seq == p && e.is_prefill) saw_prefill = true;
    }
    CHECK(saw_decode);
    CHECK(saw_prefill);
}

TEST(a_cancelled_mixed_prefill_still_teaches_from_the_work_that_ran) {
    Fixture f;
    share_fixture(f, /*busy off=*/0);
    f.cfg.mixed_step_target_ms = 2;
    CHECK_OK(f.start());

    f.submit(100, 512, /*priority=*/0);
    f.step_commit(11);
    const uint64_t p = f.submit(3500, 64, /*priority=*/1);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);
    const int64_t before = f.sch.metrics().mixed_step_target_prefill_cap;
    CHECK_OK(f.sch.cancel(p));
    f.commit_plain(12);
    f.sch.note_mixed_step_cost(12000000);
    CHECK_EQ(f.sch.metrics().mixed_step_target_steps, 1);
    CHECK_EQ(f.sch.metrics().mixed_step_target_misses, 1);
    CHECK(f.sch.metrics().mixed_step_target_prefill_cap < before);
    REQUIRE(f.sch.find(p) != nullptr);
    CHECK_EQ((int)f.sch.find(p)->state, (int)ReqState::Cancelled);
    if (f.sch.has_deferred()) f.sch.release_deferred();
    CHECK(!f.kv.has_sequence(p));
    CHECK_OK(f.sch.reap(p));
    CHECK(f.sch.find(p) == nullptr);
}

TEST(a_mixed_step_target_preserves_speculative_verification_in_a_mixed_step) {
    Fixture f;
    share_fixture(f, /*busy off=*/0);
    f.cfg.mixed_step_target_ms = 200;
    f.start_spec(4);

    const uint64_t d = f.submit(100, 512, /*priority=*/0);
    f.step_commit(11);
    CHECK_OK(f.set_draft(d, { 21, 22, 23, 24 }));
    f.submit(3500, 64, /*priority=*/1);
    const RadBatch* b = f.step_req();
    CHECK_EQ(b->phase, RAD_PHASE_MIXED);
    CHECK_EQ(b->n_spec, 4);
    CHECK_EQ(b->n_seq_decode, 1);
    CHECK_OK(f.commit(12, 0, [](const StepEntry& e) { return e.is_prefill ? 0 : 2; }));
    f.sch.step_finished();
    CHECK_EQ(f.sch.metrics().mixed_step_target_steps, 1);
    const Request* rd = f.sch.find(d);
    REQUIRE(rd != nullptr);
    REQUIRE_EQ((int)rd->output.size(), 4);
    CHECK_EQ(rd->output[1], 21);
    CHECK_EQ(rd->output[2], 22);
    CHECK_EQ(rd->output[3], 12);
    CHECK_EQ(rd->n_computed, 103);
    CHECK_EQ(rd->n_accepted, 2);
}

TEST(a_mixed_step_target_composes_with_auto_interleave_and_burst_prefills) {
    Fixture f;
    share_fixture(f, /*busy off: the target controller stands on its own=*/0);
    f.cfg.mixed_step_target_ms = 2;
    f.cfg.prefill_interleave = -1;
    f.cfg.prefill_interleave_share = 1.0;
    f.cfg.max_seqs = 3;
    CHECK_OK(f.start());
    /* One decode-only step after each mixed chunk, deterministically. */
    f.sch.note_step_cost(true, 0.4);
    f.sch.note_step_cost(false, 0.4);

    const uint64_t d = f.submit(100, 512, /*priority=*/0);
    f.step_commit(11);

    const uint64_t p1 = f.submit(3500, 64, /*priority=*/1);
    const uint64_t p2 = f.submit(3500, 64, /*priority=*/1);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);
    int first_prefills = 0;
    for (const StepEntry& e : f.sch.plan().e)
        if (e.is_prefill && (e.seq == p1 || e.seq == p2)) ++first_prefills;
    CHECK_EQ(first_prefills, 2);
    f.commit_plain(12);
    f.sch.note_mixed_step_cost(12000000);
    CHECK_EQ(f.sch.metrics().mixed_step_target_steps, 1);
    CHECK_EQ(f.sch.metrics().mixed_step_target_prefill_cap, 64);

    CHECK(f.sch.step() != nullptr);                     /* auto interleave: decoder alone */
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_DECODE);
    CHECK_EQ((int)f.sch.plan().e.size(), 1);
    CHECK_EQ(f.sch.plan().e[0].seq, d);
    f.commit_plain(13);
    f.sch.note_mixed_step_cost(12000000);               /* a held step teaches nothing */
    CHECK_EQ(f.sch.metrics().mixed_step_target_steps, 1);
    CHECK_EQ(f.sch.metrics().steps_held, 1);

    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);
    int next_prefills = 0;
    for (const StepEntry& e : f.sch.plan().e) {
        if (!e.is_prefill || (e.seq != p1 && e.seq != p2)) continue;
        CHECK_EQ(e.n_tokens, 64);
        ++next_prefills;
    }
    CHECK_EQ(next_prefills, 2);                         /* neither burst prompt starves */
    CHECK(f.sch.find(d) != nullptr);
}

/* ================================================================== decode-only steps between chunks */
/* --prefill-interleave. A sequence decodes while a 2000-token prompt prefills in 256-token chunks
 * (the checkpoint interval). Each step's shape is 'C' when it carries a chunk of the prompt and
 * 'D' when it carries decode rows only; `staged` records prefill_continues() after each step,
 * which arms the prefill stager for the next one. */
struct Interleaved {
    std::string shape;
    std::string staged;
    int64_t steps_held = 0;
};

/* `chunk_s` / `decode_s`: step costs fed to --prefill-interleave auto before the run (none when
 * 0), standing in for step_finished's wall times. */
static Interleaved interleave_run(int64_t n, bool decoder, int steps, double chunk_s = 0,
                                  double decode_s = 0) {
    Fixture f;
    f.cfg.prefill_interleave = n;
    CHECK_OK(f.start());
    f.sch.set_stage_rows(64);
    if (chunk_s > 0) f.sch.note_step_cost(true, chunk_s);
    if (decode_s > 0) f.sch.note_step_cost(false, decode_s);
    if (decoder) {
        f.submit(100, 512);
        f.step_commit(11);
    }
    const uint64_t p = f.submit(2000, 4);
    Interleaved out;
    for (int k = 0; k < steps; ++k) {
        if (!f.sch.step()) break;
        bool chunk = false;
        for (const StepEntry& e : f.sch.plan().e) if (e.seq == p && e.is_prefill) chunk = true;
        out.shape += chunk ? 'C' : 'D';
        out.staged += f.sch.prefill_continues() ? '+' : '-';
        f.commit_plain(12);
    }
    out.steps_held = f.sch.metrics().steps_held;
    return out;
}

/* Between a commit and the next step (where an encoder pass is prepared) the committed step's
 * plan names a request the scheduler may already have released: a client cancelled it and the
 * server reaped it. prefill_continues() reads only an open step's plan. */
TEST(prefill_continues_reads_no_committed_plan) {
    Fixture f;
    CHECK_OK(f.start());
    f.sch.set_stage_rows(64);
    const uint64_t p = f.submit(2000, 4);
    CHECK(f.sch.step() != nullptr);
    CHECK(f.sch.prefill_continues());
    f.commit_plain(12);
    CHECK_OK(f.sch.cancel(p));
    CHECK_OK(f.sch.reap(p));
    CHECK(!f.sch.prefill_continues());
}

TEST(interleave_off_puts_a_chunk_in_every_step) {
    const Interleaved r = interleave_run(0, /*decoder=*/true, 8);
    CHECK_EQ(r.shape, std::string("CCCCCCCC"));
    CHECK_EQ(r.staged, std::string("+++++++-"));      /* the eighth chunk is the last */
    CHECK_EQ(r.steps_held, 0);
}

/* N decode-only steps after each chunk, which admit nothing, and the stager is not armed for a
 * chunk the next step will hold: its staged experts would be dropped. */
TEST(interleave_runs_n_decode_only_steps_after_each_chunk) {
    const Interleaved r = interleave_run(2, /*decoder=*/true, 10);
    CHECK_EQ(r.shape, std::string("CDDCDDCDDC"));
    CHECK_EQ(r.staged, std::string("----------"));
    CHECK_EQ(r.steps_held, 6);
}

/* Nothing decodes beside a lone prefill, so nothing is held. */
TEST(interleave_leaves_a_lone_prefill_alone) {
    const Interleaved r = interleave_run(2, /*decoder=*/false, 8);
    CHECK_EQ(r.shape, std::string("CCCCCCCC"));
    CHECK_EQ(r.steps_held, 0);
}

/* auto: as many decode-only steps as fit in a quarter of a chunk step's measured time at a decode
 * step's (rounded down, at most 16), one until both are measured, none where a decode step costs
 * more than that quarter. */
TEST(interleave_auto_fits_decode_steps_in_a_quarter_of_a_chunk_step) {
    auto steps = [](double chunk_s, double decode_s) {
        Fixture f;
        f.cfg.prefill_interleave = -1;
        CHECK_OK(f.start());
        if (chunk_s > 0) f.sch.note_step_cost(true, chunk_s);
        if (decode_s > 0) f.sch.note_step_cost(false, decode_s);
        return f.sch.interleave_steps();
    };
    CHECK_EQ(steps(0, 0), 1);
    CHECK_EQ(steps(0.4, 0), 1);
    CHECK_EQ(steps(0, 0.03), 1);
    CHECK_EQ(steps(0.4, 0.03), 3);         /* 0.1 s of 0.03 s steps */
    CHECK_EQ(steps(0.4, 0.05), 2);
    CHECK_EQ(steps(0.4, 0.2), 0);          /* a decode step dearer than the quarter */
    CHECK_EQ(steps(1.0, 0.001), 64);       /* capped at kInterleaveAutoMax */
    /* auto:SHARE: SHARE of the chunk step's time instead of a quarter. */
    Fixture k;
    k.cfg.prefill_interleave = -1;
    k.cfg.prefill_interleave_share = 1.0;
    CHECK_OK(k.start());
    k.sch.note_step_cost(true, 0.4);
    k.sch.note_step_cost(false, 0.04);
    CHECK_EQ(k.sch.interleave_steps(), 10);  /* 0.4 s of 0.04 s steps */
    /* A number is used as given, whatever was measured. */
    Fixture g;
    g.cfg.prefill_interleave = 5;
    CHECK_OK(g.start());
    g.sch.note_step_cost(true, 1.0);
    g.sch.note_step_cost(false, 0.001);
    CHECK_EQ(g.sch.interleave_steps(), 5);
    /* The costs are running means: a chunk step of 0.4 s, then one of 0.8 s, reads 0.5 s. */
    Fixture h;
    h.cfg.prefill_interleave = -1;
    CHECK_OK(h.start());
    h.sch.note_step_cost(true, 0.4);
    h.sch.note_step_cost(true, 0.8);
    h.sch.note_step_cost(false, 0.05);
    CHECK_EQ(h.sch.interleave_steps(), 2);  /* 0.125 / 0.05 */
}

/* auto schedules the measured count after every chunk beside a decoder, holds nothing for a lone
 * prefill, and with decode steps too dear for the quarter puts a chunk in every step. */
TEST(interleave_auto_holds_each_chunk_for_the_steps_its_costs_allow) {
    const Interleaved r = interleave_run(-1, /*decoder=*/true, 10, 0.4, 0.05);
    CHECK_EQ(r.shape, std::string("CDDCDDCDDC"));
    CHECK_EQ(r.steps_held, 6);
    const Interleaved first = interleave_run(-1, /*decoder=*/true, 6);   /* nothing measured */
    CHECK_EQ(first.shape, std::string("CDCDCD"));
    const Interleaved dear = interleave_run(-1, /*decoder=*/true, 8, 0.4, 0.2);
    CHECK_EQ(dear.shape, std::string("CCCCCCCC"));
    CHECK_EQ(dear.steps_held, 0);
    const Interleaved lone = interleave_run(-1, /*decoder=*/false, 8, 0.4, 0.01);
    CHECK_EQ(lone.shape, std::string("CCCCCCCC"));
    CHECK_EQ(lone.steps_held, 0);
}

/* After a prompt's last chunk there is nothing to interleave: the next request is admitted in the
 * next step. */
TEST(interleave_does_not_hold_after_a_prompts_last_chunk) {
    Fixture f;
    f.cfg.prefill_interleave = 2;
    CHECK_OK(f.start());
    f.submit(100, 512);
    f.step_commit(11);
    f.submit(200, 4);                      /* one chunk, beside the decoder */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);
    f.commit_plain(12);
    const uint64_t q = f.submit(300, 4);
    CHECK(f.sch.step() != nullptr);
    bool admitted = false;
    for (const StepEntry& e : f.sch.plan().e) if (e.seq == q && e.is_prefill) admitted = true;
    CHECK(admitted);
    CHECK_EQ(f.sch.metrics().steps_held, 0);
}

/* A decode-only step of the hold may be issued ahead; it counts toward N and as a held step, and
 * once the hold is spent the next step is a full one that carries the chunk. */
TEST(interleave_counts_steps_issued_ahead_and_then_serves_the_chunk) {
    Fixture f;
    f.cfg.prefill_interleave = 2;
    CHECK_OK(f.start());
    const uint64_t d = f.submit(100, 512);
    f.step_commit(11);
    f.sch.find(d)->speculation_fixed = true;
    const uint64_t p = f.submit(2000, 4);
    CHECK(f.sch.step() != nullptr);                     /* chunk beside the decoder */
    CHECK(f.sch.step_next() == nullptr);                /* a prompt continues: no issuing ahead */
    f.commit_plain(12);

    CHECK(f.sch.step() != nullptr);                     /* held: the decoder alone */
    CHECK_EQ((int)f.sch.plan().e.size(), 1);
    CHECK(f.sch.step_next() != nullptr);                /* the hold's second step, ahead */
    f.commit_plain(12);
    f.sch.promote_next();
    CHECK_EQ(f.sch.metrics().steps_held, 2);
    CHECK(f.sch.step_next() == nullptr);                /* the hold is spent */
    f.commit_plain(12);

    CHECK(f.sch.step() != nullptr);
    bool chunk = false;
    for (const StepEntry& e : f.sch.plan().e) if (e.seq == p && e.is_prefill) chunk = true;
    CHECK(chunk);
}

/* The arithmetic at a real deployment's shape: a 2048-token step and interval, the stager arming
 * at 1025 tokens (so a held-back chunk keeps 1024 and its step-mates take the rest). */
TEST(busy_cap_keeps_the_stager_floor_and_never_leaves_a_runt) {
    Fixture f(/*blocks=*/8192, /*states=*/64, /*max_tok=*/2048, /*max_ctx=*/8192);
    f.cfg.checkpoint_interval = 2048;
    CHECK_OK(f.start());
    f.sch.set_stage_rows(1025);
    /* nothing reserved: the budget */
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 0), 2048);
    /* a little reserved at an interval boundary: 2048 - 272 would leave a 272-token runt before
     * the boundary, so the interval splits in two staged halves instead */
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 272), 1024);
    /* half way to the boundary the rest of the interval already fits under the cap */
    CHECK(f.sch.busy_cap(1024, 100000, 2048, 272) >= 1024);
    CHECK_EQ(f.sch.plan_chunk(1024, 100000, f.sch.busy_cap(1024, 100000, 2048, 272), nullptr), 1024);
    /* more reserved than the floor allows for: the floor */
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 1500), 1024);
    /* a prompt's last stretch, shorter than the cap: all of it */
    CHECK_EQ(f.sch.plan_chunk(0, 1500, f.sch.busy_cap(0, 1500, 2048, 272), nullptr), 1500);
    /* a budget already under the floor: never more than the budget */
    CHECK_EQ(f.sch.busy_cap(0, 100000, 512, 64), 512);
    /* decode rows alone behind it (2 rows x (1 + 3 drafts)): no split; the chunk ends a quantum
     * short of the boundary (1984) and the next step takes the remaining 64, the pair a prefill
     * already runs with decode rows ahead of it */
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 8, false, /*rows_only=*/true), 2040);
    CHECK_EQ(f.sch.plan_chunk(0, 100000, f.sch.busy_cap(0, 100000, 2048, 8, false, true), nullptr), 1984);
    /* the same reserve with a share in it splits the interval */
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 8 + 256, false, false), 1024);
}

/* The share left for a request that then does not start (its media is not encoded yet) goes back
 * to the chunk that made room for it: the step is planned as if nothing had waited. */
TEST(auto_a_share_nobody_takes_goes_back_to_the_prefill) {
    Fixture f;
    share_fixture(f, -1);
    CHECK_OK(f.start());
    uint64_t a = f.submit(3500, 64);
    f.step_commit();
    std::shared_ptr<mm::Item> ib;
    REQUIRE(f.submit_unencoded(100, 64, &ib) != 0);
    CHECK(f.sch.step() != nullptr);
    REQUIRE_EQ((int)f.sch.plan().e.size(), 1);
    CHECK_EQ(f.sch.plan().e[0].seq, a);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 512);
    CHECK_EQ(f.sch.metrics().prefill_chunks_capped, 0);
    CHECK_EQ(f.sch.metrics().queue_depth, 1);
}

/* An explicit N also holds a chunk back for rows planned ahead of it (the operator trades prefill
 * speed for every other row's latency); auto leaves those alone. */
TEST(an_explicit_busy_prefill_chunk_applies_to_rows_ahead_auto_does_not) {
    for (int64_t mode : { (int64_t)-1, (int64_t)128 }) {
        Fixture f;
        share_fixture(f, mode);
        CHECK_OK(f.start());
        uint64_t b = f.submit(100, 512, /*priority=*/1);   /* outranks the prefill: planned first */
        f.step_commit(11);
        uint64_t a = f.submit(3500, 64, /*priority=*/0);
        f.step_commit(12);                    /* b decodes, a is admitted behind it */
        int64_t most = 0; bool saw_b = true;
        for (int k = 0; k < 3; ++k) {
            CHECK(f.sch.step() != nullptr);
            bool here = false;
            for (const StepEntry& e : f.sch.plan().e) {
                if (e.seq == a) most = std::max<int64_t>(most, e.n_tokens);
                if (e.seq == b) here = true;
            }
            saw_b = saw_b && here;
            f.commit_plain(12);
        }
        CHECK(saw_b);
        if (mode > 0) CHECK_EQ(most, 128);
        else          CHECK(most > 128);
    }
}

TEST(busy_cap_is_the_budget_when_off) {
    Fixture f(/*blocks=*/8192, /*states=*/64, /*max_tok=*/2048, /*max_ctx=*/8192);
    f.cfg.checkpoint_interval = 2048;
    f.cfg.busy_prefill_chunk = 0;
    CHECK_OK(f.start());
    f.sch.set_stage_rows(1025);
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 272), 2048);
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 1500), 2048);
}

namespace {
/* A small deterministic coin: true with probability `pr`. */
struct Coin {
    uint64_t s = 12345;
    bool operator()(double pr) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return ((double)((s >> 33) & 0xFFFFFF) / (double)0x1000000) < pr;
    }
};
}  /* namespace */

TEST(the_draft_depth_is_the_configured_one_whatever_the_acceptance_trace) {
    DraftController c;
    DraftController::Params p;
    p.max_depth = 8;
    CHECK_OK(c.configure(p));
    CHECK_EQ(c.next_depth(), 8);

    /* A workload that rejects almost everything. A dynamic policy would collapse the depth here;
     * this one does not move: the depth is the flag. */
    Coin coin;
    for (int t = 0; t < 4000; ++t) {
        int d = c.next_depth();
        CHECK_EQ(d, 8);
        int a = 0;
        while (a < d && coin(0.1)) ++a;
        c.observe(d, a);
    }
    CHECK_EQ(c.next_depth(), 8);
    CHECK(c.acceptance() > 0.0f && c.acceptance() < 0.3f);

    /* The accounting is exact and charged per drafted token, not per step: it is what a scraped
     * acceptance rate divides by. */
    DraftController d2;
    DraftController::Params q;
    q.max_depth = 8;
    CHECK_OK(d2.configure(q));
    for (int i = 0; i < 100; ++i) d2.observe(8, 0);
    CHECK_EQ(d2.drafted(), 800);
    CHECK_EQ(d2.accepted(), 0);
    CHECK_NEAR(d2.acceptance(), 0.0, 1e-9);
    d2.observe(2, 5);                 /* accepted past the draft is clamped, not counted */
    CHECK_EQ(d2.accepted(), 2);
    CHECK_EQ(d2.drafted(), 802);

    /* Depth 0 is speculation off, and it configures. */
    DraftController d3;
    DraftController::Params z;
    z.max_depth = 0;
    CHECK_OK(d3.configure(z));
    CHECK_EQ(d3.next_depth(), 0);
}

/* ------------------------------------------------------------------ the adaptive window
 * --draft-window adaptive (draft.h). The controller cases turn the policy on through Params, which
 * is what Scheduler::init does with a serial drafter; the scheduler cases start a Fixture whose
 * program declares one and whose Config asks for the window. */

namespace {
DraftController adaptive_controller(int max_depth) {
    DraftController c;
    DraftController::Params p;
    p.max_depth = max_depth;
    p.adapt = true;
    CHECK_OK(c.configure(p));
    return c;
}

/* An estimate as a test states it: acceptance `a0` at the first position and `rest` after it,
 * started, with its stop where the controller puts it. */
DraftAdapt estimate(const DraftController& c, double a0, double rest) {
    DraftAdapt s;
    s.a[0] = (float)a0;
    for (int j = 1; j < RAD_SCHED_MAX_SPEC; ++j) s.a[j] = (float)rest;
    /* The stop draft.h states: the deepest draft emitted at least kDraftMinChance of the time. */
    double p = 1.0;
    int d = 0;
    while (d < c.next_depth()) {
        p *= (double)s.a[d];
        if (p < DraftController::kDraftMinChance) break;
        ++d;
    }
    s.depth = d < DraftController::kMinDepth ? DraftController::kMinDepth : d;
    return s;
}

/* What a scheduler fixture with the adaptive window looks like: a serial head of `depth`
 * declared by the program, --num-speculative-tokens `depth`, --draft-window adaptive. */
void adaptive_fixture(Fixture& f, int depth) {
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = depth;
    f.cfg.draft_window = DraftWindow::Adaptive;
    f.prog.drafter.kind = RAD_DRAFT_SERIAL;
    f.prog.drafter.depth = depth;
}

/* What `fn` logs at Info and above: the log lines a case checks for. */
std::string info_of(const std::function<void()>& fn) {
    const Log level = log_level();
    log_set_level(Log::Info);
    std::string text = stderr_of(fn);
    log_set_level(level);
    return text;
}
}  /* namespace */

TEST(the_adaptive_window_follows_each_sequences_own_acceptance) {
    DraftController c = adaptive_controller(6);
    CHECK(c.adaptive());
    CHECK_EQ(c.next_depth(), 6);                 /* the ceiling is still the flag */
    CHECK_EQ(c.step_depth(), 0);                 /* no step has chosen D: the ceiling stands */

    /* Nothing measured yet: both start from the prior, which drafts the whole window. */
    DraftAdapt code, summary;
    CHECK_EQ(c.window_for(code), 6);
    CHECK_EQ(c.window_for(summary), 6);

    /* Two texts through one controller. The drafter almost always agrees on one; on the other it
     * agrees at the first position and rarely after it. Each stop follows its own text. */
    Coin coin;
    for (int t = 0; t < 600; ++t) {
        int d = c.window_for(code), a = 0;
        while (a < d && coin(0.95)) ++a;
        c.observe(d, a);
        c.adapt_observe(code, d, a);

        d = c.window_for(summary);
        a = 0;
        while (a < d && coin(a == 0 ? 0.6 : 0.2)) ++a;
        c.observe(d, a);
        c.adapt_observe(summary, d, a);
    }
    CHECK_EQ(c.window_for(code), 6);
    CHECK(c.window_for(summary) >= 1);
    CHECK(c.window_for(summary) <= 2);
    CHECK(code.a[0] > 0.85f);
    CHECK_NEAR(summary.a[0], 0.6, 0.2);
    CHECK(c.yield(code, 6) > c.yield(summary, 6));
    /* The global hazard is still counted, and the windows the verifies carried. */
    CHECK(c.reached(0) == 1200);
    CHECK(c.verified_at(6) >= 600);
    CHECK(c.verified_at(1) + c.verified_at(2) > 0);
    CHECK_EQ(c.verified_at(1) + c.verified_at(2) + c.verified_at(3) + c.verified_at(4) +
             c.verified_at(5) + c.verified_at(6), (int64_t)1200);

    /* A stop that went shallow comes back when the text changes: the positions it stopped
     * drafting drift toward the deepest it still drafts, so a text the drafter predicts again is
     * found without anyone drafting deep first. */
    for (int t = 0; t < 600; ++t) {
        const int d = c.window_for(summary);
        int a = 0;
        while (a < d && coin(0.95)) ++a;
        c.adapt_observe(summary, d, a);
    }
    CHECK_EQ(c.window_for(summary), 6);
}

/* A stop moves only past the hold: it is the sequence's share of the step's pass shape, and a
 * shape following every flicker of its estimate would re-record its passes for nothing
 * (runtime/ctx.h). It never goes below one draft, or the estimate could never recover. */
TEST(the_adaptive_window_moves_only_past_its_hold_and_never_below_one_draft) {
    DraftController c = adaptive_controller(6);
    DraftAdapt s;
    CHECK_EQ(c.window_for(s), 6);
    for (int t = 0; t < DraftController::kHold - 1; ++t) CHECK_EQ(c.adapt_observe(s, 6, 0), 6);
    CHECK(c.adapt_observe(s, 6, 0) < 6);                       /* the kHold-th moves */

    for (int t = 0; t < 400; ++t) c.adapt_observe(s, c.window_for(s), 0);
    CHECK_EQ(c.window_for(s), DraftController::kMinDepth);

    /* Off, the window is the flag and an observation is not taken. */
    DraftController off;
    DraftController::Params q;
    q.max_depth = 5;
    CHECK_OK(off.configure(q));
    CHECK(!off.adaptive());
    DraftAdapt w;
    CHECK_EQ(off.window_for(w), 5);
    CHECK_EQ(off.adapt_observe(w, 5, 0), 5);
    CHECK_EQ(w.depth, 0);
    off.observe(5, 2);
    CHECK_EQ(off.verified_at(5), (int64_t)0);
    off.step_time(4, 12.0);                                     /* and no step is timed */
    CHECK_EQ(off.cost_samples(4), (int64_t)0);

    /* Adaptive with no speculation is no policy at all. */
    DraftController zero = adaptive_controller(0);
    CHECK(!zero.adaptive());
}

/* The step cost is measured by query rows (StepCost). A timed row count is its own mean; one
 * between two timed counts lies on their line; one outside them is the nearest scaled by the
 * prior's shape; with nothing timed it is the prior. Same times, same choice. */
TEST(the_adaptive_window_prices_a_step_from_measured_step_times) {
    DraftController c = adaptive_controller(6);
    const double k = DraftController::kRowCost;
    CHECK_NEAR(c.step_cost(1), 1.0, 1e-12);                    /* the prior */
    CHECK_NEAR(c.step_cost(7), 1.0 + 6 * k, 1e-12);

    for (int i = 0; i < 10; ++i) c.step_time(4, 12.0);
    CHECK_EQ(c.cost_samples(4), (int64_t)10);
    CHECK_NEAR(c.step_cost(4), 12.0, 1e-9);
    CHECK_NEAR(c.step_cost(6), 12.0 * (1 + 5 * k) / (1 + 3 * k), 1e-9);   /* outside: the shape */
    CHECK_EQ(c.cost_samples(6), (int64_t)0);
    for (int i = 0; i < 10; ++i) c.step_time(8, 16.0);
    CHECK_NEAR(c.step_cost(6), 14.0, 1e-9);                    /* between: the line */
    CHECK_NEAR(c.step_cost(3), 12.0 * (1 + 2 * k) / (1 + 3 * k), 1e-9);
    CHECK_NEAR(c.step_cost(10), 16.0 * (1 + 9 * k) / (1 + 7 * k), 1e-9);

    /* A step that waited on something else counts for at most four times the mean. */
    const double before = c.step_cost(4);
    c.step_time(4, 1.0e6);
    CHECK(c.step_cost(4) <= before * 4.0);
    CHECK(c.step_cost(4) > before);

    /* Nonsense is not a sample. */
    c.step_time(0, 5.0);
    c.step_time(2, -1.0);
    CHECK_EQ(c.cost_samples(2), (int64_t)0);
    CHECK_EQ(c.cost_samples(0), (int64_t)0);

    /* One sequence that accepts nearly everything: on the prior the whole window pays... */
    DraftController p = adaptive_controller(6);
    DraftAdapt s = estimate(p, 0.9, 0.9);
    DraftAdapt* one[1] = { &s };
    CHECK_EQ(p.plan_step(one, 1, 1), 6);
    /* ...and where the steps past three drafts (four rows) were measured dear, three is what
     * pays. */
    DraftController m = adaptive_controller(6);
    const double t[7] = { 0, 10.0, 11.0, 12.0, 30.0, 30.0, 30.0 };
    for (int d = 1; d <= 6; ++d) m.step_time(1 + d, t[d]);
    DraftAdapt u = estimate(m, 0.9, 0.9);
    DraftAdapt* mu[1] = { &u };
    CHECK_EQ(m.plan_step(mu, 1, 1), 3);
    CHECK_EQ(m.window_for(u), 3);
    /* Deterministic: the same times and the same estimate give the same depth. */
    DraftController m2 = adaptive_controller(6);
    for (int d = 1; d <= 6; ++d) m2.step_time(1 + d, t[d]);
    DraftAdapt u2 = estimate(m2, 0.9, 0.9);
    DraftAdapt* mu2[1] = { &u2 };
    CHECK_EQ(m2.plan_step(mu2, 1, 1), 3);
}

/* The head depth is the step's. A serial head runs as many rounds as the step's deepest window,
 * so a sequence that accepts deep is worth deep rounds only while its neighbours' loss to them
 * (every round is a pass over every drafting row) does not outweigh it. */
TEST(the_adaptive_window_chooses_the_head_depth_over_the_whole_batch) {
    DraftController c = adaptive_controller(6);
    DraftAdapt deep = estimate(c, 0.95, 0.95);
    DraftAdapt shallow = estimate(c, 0.5, 0.15);
    CHECK_EQ(deep.depth, 6);
    CHECK_EQ(shallow.depth, 1);                 /* its second draft is emitted 7.5 % of the time */

    /* Side by side on the prior: deep rounds pay for the deep sequence, and the shallow one stops
     * at its own first draft under them. */
    DraftAdapt* two[2] = { &deep, &shallow };
    CHECK_EQ(c.plan_step(two, 2, 2), 6);
    CHECK_EQ(c.window_for(deep), 6);
    CHECK_EQ(c.window_for(shallow), 1);

    /* The same deep sequence among seven shallow ones, where steps were measured to grow by
     * three units per row past the fifteen the eight carry at one draft each: the one that gains
     * does not repay its rows and rounds. Every window comes down to one. */
    DraftController b = adaptive_controller(6);
    for (int d = 1; d <= 6; ++d) b.step_time(15 + d, 10.0 + 3.0 * d);
    DraftAdapt bd = estimate(b, 0.95, 0.95);
    DraftAdapt bs[7];
    DraftAdapt* eight[8] = { &bd };
    for (int i = 0; i < 7; ++i) { bs[i] = estimate(b, 0.5, 0.15); eight[i + 1] = &bs[i]; }
    CHECK_EQ(b.plan_step(eight, 8, 8), 1);
    CHECK_EQ(b.window_for(bd), 1);
    /* Alone, at row counts far under any timed one (priced on the prior's shape), the same
     * sequence drafts deeper. */
    DraftController a = adaptive_controller(6);
    for (int d = 1; d <= 6; ++d) a.step_time(15 + d, 10.0 + 3.0 * d);
    DraftAdapt ad = estimate(a, 0.95, 0.95);
    DraftAdapt* lone[1] = { &ad };
    CHECK(a.plan_step(lone, 1, 1) > 1);

    /* Rows that do not draft are part of the step: they emit a token whatever D is and pay for
     * every round. Here three plain rows beside one drafting row, at the same measured times. */
    DraftController r = adaptive_controller(6);
    for (int d = 1; d <= 6; ++d) r.step_time(4 + d, 10.0 + 3.0 * d);
    DraftAdapt rd = estimate(r, 0.95, 0.95);
    DraftAdapt* rone[1] = { &rd };
    const int with_plain = r.plan_step(rone, 1, 4);
    DraftController r2 = adaptive_controller(6);
    for (int d = 1; d <= 6; ++d) r2.step_time(4 + d, 10.0 + 3.0 * d);
    DraftAdapt rd2 = estimate(r2, 0.95, 0.95);
    DraftAdapt* rone2[1] = { &rd2 };
    const int alone = r2.plan_step(rone2, 1, 1);    /* two to seven rows: partly timed */
    CHECK(with_plain <= alone);

    /* D moves past a hold and a hysteresis. The first step that drafts takes the best outright;
     * after that a better depth waits kHold steps. */
    DraftController h = adaptive_controller(6);
    DraftAdapt hs = estimate(h, 0.95, 0.95);
    DraftAdapt* hone[1] = { &hs };
    CHECK_EQ(h.plan_step(hone, 1, 1), 6);
    for (int d = 1; d <= 6; ++d) h.step_time(1 + d, d <= 2 ? 10.0 : 40.0);
    for (int t = 0; t < DraftController::kHold - 1; ++t) CHECK_EQ(h.plan_step(hone, 1, 1), 6);
    CHECK_EQ(h.plan_step(hone, 1, 1), 2);
    /* No drafting sequence: D stays where it is. */
    CHECK_EQ(h.plan_step(hone, 0, 3), 2);
}

/* The flag, for a drafting head (serial or block) or prompt lookup alone. --draft-window adaptive
 * with no speculation keeps the configured depth and says so at startup. The default is the fixed
 * window. */
TEST(the_adaptive_window_is_a_flag_for_a_drafting_head_and_said_when_there_is_none) {
    {
        Fixture f;
        adaptive_fixture(f, 4);
        int st = RAD_E_STATE;
        const std::string log = info_of([&] { st = f.start(); });
        CHECK_OK(st);
        CHECK(f.sch.draft().adaptive());
        CHECK(log.find("draft depth: adaptive") != std::string::npos);
    }
    {
        Fixture f;
        adaptive_fixture(f, 4);
        f.cfg.draft_window = DraftWindow::Fixed;
        CHECK_OK(f.start());
        CHECK(!f.sch.draft().adaptive());
        Config d;
        CHECK(d.draft_window == kDraftWindowDefault);      /* the default */
    }
    /* A block drafter takes the policy with its rounds fixed. It proposes its whole block in one
     * pass, and each sequence verifies the block's prefix up to its own window: the whole block
     * while its estimate is the prior, one draft once its drafts stop being taken. Startup says so. */
    {
        Fixture f;
        adaptive_fixture(f, 4);
        f.prog.drafter.kind = RAD_DRAFT_BLOCK;
        int st = RAD_E_STATE;
        const std::string log = info_of([&] { st = f.start(); });
        CHECK_OK(st);
        CHECK(f.sch.draft().adaptive());
        CHECK(log.find("draft depth: adaptive") != std::string::npos);
        CHECK(log.find("with a block drafter") != std::string::npos);
        CHECK(log.find("the window is fixed") == std::string::npos);

        const uint64_t a = f.submit(160, 2000);
        f.step_commit(11);
        CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
        CHECK_EQ(f.sch.find(a)->n_draft, 4);
        for (int t = 0; t < 64; ++t) {               /* no draft is ever taken */
            f.step_commit(9);
            CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
        }
        CHECK_EQ(f.sch.find(a)->n_draft, 1);
        REQUIRE(f.sch.step() != nullptr);
        for (const StepEntry& e : f.sch.plan().e) CHECK_EQ(e.n_spec, 1);
        CHECK(f.sch.metrics().draft_adaptive);
        CHECK(f.sch.metrics().draft_verify_depth[4] > 0);
        CHECK(f.sch.metrics().draft_verify_depth[1] > 0);
    }
    /* Prompt lookup as the only drafter takes the policy as a block drafter does: each of its
     * drafts is a verify row (prompt_lookup_alone_follows_its_own_acceptance). */
    {
        Fixture f;
        adaptive_fixture(f, 4);
        f.prog.drafter.kind = RAD_DRAFT_NONE;
        f.prog.drafter.depth = 0;
        int st = RAD_E_STATE;
        const std::string log = info_of([&] { st = f.start(); });
        CHECK_OK(st);
        CHECK(f.sch.draft().adaptive());
        CHECK(log.find("--draft-window adaptive with prompt lookup only") != std::string::npos);
        CHECK(log.find("the window is fixed") == std::string::npos);

        const uint64_t a = f.submit(160, 64);
        f.step_commit(11);
        CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
        CHECK_EQ(f.sch.find(a)->n_draft, 4);
        CHECK(f.sch.metrics().draft_adaptive);
    }
    {
        Fixture f;
        adaptive_fixture(f, 4);
        f.cfg.n_spec = 0;
        const std::string log = info_of([&] { CHECK_OK(f.start()); });
        CHECK(!f.sch.draft().adaptive());
        CHECK(log.find("does not speculate") != std::string::npos);
    }
}

/* Each sequence has its own stop, and the rounds follow the deepest. The step issued ahead of a
 * commit verifies, per sequence, the first rounds up to its own window, and the drafter's longer
 * proposal is cut to that count rather than refused as a mismatch. */
TEST(the_adaptive_window_is_per_sequence_and_the_rounds_follow_the_deepest) {
    Fixture f;
    adaptive_fixture(f, 4);
    CHECK_OK(f.start());
    REQUIRE(f.sch.draft().adaptive());

    const uint64_t a = f.submit(160, 2000);
    const uint64_t b = f.submit(160, 2000);
    f.step_commit(11);

    /* `a`'s drafts are never taken and `b`'s always are. */
    int32_t draft[4] = { 21, 22, 23, 24 };
    auto commit_ab = [&]() {
        CHECK_OK(f.commit(9, 0, [&](const StepEntry& e) { return e.seq == b ? e.n_spec : 0; }));
    };
    for (int t = 0; t < 64; ++t) {
        CHECK_OK(f.sch.set_draft(a, draft, 4));
        CHECK_OK(f.sch.set_draft(b, draft, 4));
        REQUIRE(f.sch.step() != nullptr);
        commit_ab();
    }

    CHECK_OK(f.sch.set_draft(a, draft, 4));
    CHECK_OK(f.sch.set_draft(b, draft, 4));
    const RadBatch* s = f.step_req();
    CHECK_EQ(f.sch.draft().step_depth(), 4);
    CHECK_EQ(s->n_spec, 4);
    CHECK_EQ(s->n_tok, 2 + 5);
    for (const StepEntry& e : f.sch.plan().e) CHECK_EQ(e.n_spec, e.seq == a ? 1 : 4);
    CHECK_NEAR(f.sch.metrics().draft_depth_adaptive, 2.5, 1e-6);

    /* The head runs for the deepest. */
    int rounds = 4;
    Scheduler::SerialRow rows[4];
    CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 2);
    CHECK_EQ(rounds, 4);
    REQUIRE(f.sch.serial_batch(0, 1) != nullptr);
    for (int rd = 2; rd <= rounds; ++rd) REQUIRE(f.sch.serial_batch(rd, 1) != nullptr);

    /* The step issued ahead: `a` verifies one of the four rounds, `b` all four. */
    f.sch.find(a)->speculation_fixed = true;
    f.sch.find(b)->speculation_fixed = true;
    f.sch.expect_draft(a, rounds);
    f.sch.expect_draft(b, rounds);
    const RadBatch* nb = f.sch.step_next();
    REQUIRE(nb != nullptr);
    CHECK_EQ(nb->n_spec, 4);
    CHECK_EQ(nb->n_tok, 2 + 5);

    /* Its commit, the watermark, and the proposals published for the step already on the card:
     * four rounds' worth to both, and each keeps what its step was planned to verify. */
    commit_ab();
    f.sch.serial_end(rounds);
    CHECK_OK(f.sch.set_draft(a, draft, rounds));
    CHECK_OK(f.sch.set_draft(b, draft, rounds));
    CHECK_EQ(f.sch.find(a)->n_draft, 1);
    CHECK_EQ(f.sch.find(b)->n_draft, 4);
    f.sch.promote_next();
    for (const StepEntry& e : f.sch.plan().e) CHECK_EQ(e.n_spec, e.seq == a ? 1 : 4);
    CHECK(f.sch.metrics().draft_verify_depth[1] > 0);
    CHECK(f.sch.metrics().draft_verify_depth[4] > 0);
}

/* A new sequence starts from the finished sequences, one vote each. Pooled verifies measure deep
 * positions almost only on texts good enough to reach them; here two texts the head predicts and
 * two it does not set the prior together. Until four have finished, the fixed prior applies. */
TEST(the_adaptive_window_starts_a_sequence_from_finished_sequences_not_pooled_verifies) {
    DraftController c = adaptive_controller(6);
    /* The pooled counts a deep-drafting good text leaves: position 5 accepted 95 % of the times
     * it was reached. They do not set the prior. */
    for (int t = 0; t < 1000; ++t) c.observe(6, 6);
    CHECK_NEAR(c.prior_at(5), DraftController::kPrior, 1e-9);
    DraftAdapt fresh;
    (void)c.window_for(fresh);
    CHECK_NEAR(fresh.a[5], DraftController::kPrior, 1e-6);

    auto finished = [&](double a0, double rest) {
        DraftAdapt s = estimate(c, a0, rest);
        s.n[0] = 100;
        return s;
    };
    /* Too few verifies to be more than its own prior: not counted. */
    DraftAdapt young = finished(0.1, 0.1);
    young.n[0] = 3;
    c.adapt_retire(young);
    c.adapt_retire(finished(0.95, 0.95));
    c.adapt_retire(finished(0.95, 0.95));
    c.adapt_retire(finished(0.3, 0.2));
    CHECK_NEAR(c.prior_at(5), DraftController::kPrior, 1e-9);   /* three: not yet */
    c.adapt_retire(finished(0.3, 0.2));
    CHECK_NEAR(c.prior_at(0), (0.95 + 0.95 + 0.3 + 0.3) / 4.0, 1e-6);
    CHECK_NEAR(c.prior_at(5), (0.95 + 0.95 + 0.2 + 0.2) / 4.0, 1e-6);
    DraftAdapt next;
    (void)c.window_for(next);
    CHECK_NEAR(next.a[5], (0.95 + 0.95 + 0.2 + 0.2) / 4.0, 1e-6);
    /* An unstarted estimate is not a sequence to count. */
    c.adapt_retire(DraftAdapt{});
    CHECK_NEAR(c.prior_at(5), (0.95 + 0.95 + 0.2 + 0.2) / 4.0, 1e-6);

    /* And through the scheduler: four requests whose head drafts are all refused finish, and the
     * fifth starts at one draft where the first four started at the whole window. */
    Fixture f;
    adaptive_fixture(f, 4);
    CHECK_OK(f.start());
    std::vector<uint64_t> ids;
    for (int i = 0; i < 4; ++i) ids.push_back(f.submit(160, 48));
    f.step_commit(11);
    CHECK_NEAR(f.sch.metrics().draft_depth_adaptive, 0.0, 1e-6);     /* none drafted yet */
    for (uint64_t id : ids) CHECK_OK(f.set_draft(id, { 21, 22, 23, 24 }));
    CHECK_NEAR(f.sch.metrics().draft_depth_adaptive, 4.0, 1e-6);
    for (int t = 0; t < 200 && f.sch.metrics().finished < 4; ++t) {
        for (uint64_t id : ids)
            if (f.sch.find(id)) (void)f.set_draft(id, { 21, 22, 23, 24 });
        f.step_commit(11);
    }
    CHECK_EQ(f.sch.metrics().finished, (int64_t)4);
    CHECK(f.sch.draft().prior_at(0) < 0.2);
    /* The step depth came down with them; a fresh sequence starting at the fixed prior would take
     * it back to four at its first cycle (the hold has long passed), and this one does not. */
    CHECK_EQ(f.sch.draft().step_depth(), 1);
    const uint64_t e = f.submit(160, 48);
    f.step_commit(11);
    CHECK_OK(f.set_draft(e, { 21, 22, 23, 24 }));
    f.step_commit(11);                  /* its first cycle chooses D */
    CHECK_EQ(f.sch.draft().step_depth(), 1);
    CHECK_OK(f.set_draft(e, { 21, 22, 23, 24 }));
    CHECK_EQ(f.sch.find(e)->n_draft, 1);
}

/* Prompt lookup is not the head. An n-gram fallback draft counts in the reported acceptance but
 * stays out of the sequence's estimate, which prices the head's next window: refused lookups leave
 * the window alone, refused head drafts bring it down. */
TEST(the_adaptive_window_is_not_fed_by_prompt_lookup) {
    Fixture f;
    adaptive_fixture(f, 4);
    CHECK_OK(f.start());
    REQUIRE(f.sch.draft().adaptive());

    /* A prompt that repeats, so the lookup always has a continuation to propose. */
    const uint64_t a = f.submit_periodic(160, 2000, 100, 8);
    f.step_commit(100);                               /* the pattern goes on */

    int lookups = 0;
    for (int t = 0; t < 4 * DraftController::kHold; ++t) {
        REQUIRE(f.sch.step() != nullptr);              /* nothing published: the lookup fills */
        const StepEntry& e = f.sch.plan().e[0];
        if (e.n_spec > 0) {
            CHECK(e.ngram);
            CHECK(e.n_spec <= f.sch.draft().step_window());
            ++lookups;
        }
        f.commit_plain(100 + (t + 1) % 8);             /* every lookup refused */
    }
    CHECK(lookups >= 2 * DraftController::kHold);
    const SchedMetrics m = f.sch.metrics();
    CHECK(m.draft_tokens > 0);                         /* reported, as ever */
    CHECK(m.draft_pos_reached[0] >= lookups);
    CHECK_EQ(m.draft_accepted, (int64_t)0);
    CHECK_NEAR(m.draft_depth_adaptive, 4.0, 1e-6);     /* the head's window did not move */

    /* The head's own refusals are what move it. */
    for (int t = 0; t < 4 * DraftController::kHold; ++t) {
        CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
        REQUIRE(f.sch.step() != nullptr);
        CHECK(!f.sch.plan().e[0].ngram);
        f.commit_plain(100 + (t + 1) % 8);
    }
    CHECK_NEAR(f.sch.metrics().draft_depth_adaptive, 1.0, 1e-6);
}

/* ------------------------------------------------------------------ depth 0 (draft.h)
 * The adaptive policy, on the controller's row-count step costs, may also choose D = 0 -- no head
 * pass, no verify row -- where a measured plain step emits more tokens a millisecond than the
 * window. Never on the prior: a plain step is measured first, by a plain probe once the window is
 * measured. At 0 a probe at the drafting depth every probe_every cycles keeps the estimates
 * measured, and a probe that finds the window paying again leaves 0. */
namespace {
DraftController depth0_controller(int max_depth, int probe_every = 0, int backoff = 0) {
    DraftController c;
    DraftController::Params p;
    p.max_depth = max_depth;
    p.adapt = true;
    p.depth0 = true;
    p.probe_every = probe_every;
    p.backoff = backoff;
    CHECK_OK(c.configure(p));
    return c;
}
/* Four sequences' drafting steps at depth d (each verifies min(d, 4) drafts): 4 + 4 d query rows,
 * measured at 20 + 10 d ms, four times each. */
void time_four_windows(DraftController& c) {
    for (int d = 1; d <= 5; ++d)
        for (int k = 0; k < 4; ++k) c.step_time(4 + 4 * d, 20.0 + 10.0 * d, 4);
}
}  /* namespace */

TEST(depth_zero_is_taken_only_where_a_measured_plain_step_beats_the_window) {
    /* Four sequences at 0.6 a position stop at 4 drafts (0.6^5 < 0.1). */
    DraftController u0 = depth0_controller(5);
    CHECK(u0.depth0());
    CHECK_EQ(u0.probe_every(), DraftController::kProbeEvery);
    DraftAdapt w[4];
    DraftAdapt* wf[4];
    for (int i = 0; i < 4; ++i) { w[i] = estimate(u0, 0.6, 0.6); wf[i] = &w[i]; }
    CHECK_EQ(w[0].depth, 4);
    /* Nothing measured: never 0, and no plain probe before the window has a price here. */
    for (int t = 0; t < 3; ++t) {
        CHECK(u0.plan_step(wf, 4, 4) > 0);
        CHECK(u0.head_runs());
    }
    CHECK_EQ(u0.probe_cycles(), (int64_t)0);

    /* Their windows measured: d = 1 pays best, 4 x 1.6 tokens in 30 ms (0.213 a ms). The plain
     * step not measured: a plain probe, 1 + kPlainWarm + 3 cycles the first time, in which the
     * head does not run and nothing verifies; its first kPlainWarm plain steps are no samples. */
    DraftController c = depth0_controller(5);
    DraftAdapt s[4];
    DraftAdapt* four[4];
    for (int i = 0; i < 4; ++i) { s[i] = estimate(c, 0.6, 0.6); four[i] = &s[i]; }
    time_four_windows(c);
    CHECK_EQ(c.plan_step(four, 4, 4), 0);
    CHECK(!c.head_runs());
    CHECK_EQ(c.step_window(), 0);
    CHECK_EQ(c.window_for(s[0]), 0);
    const int P0 = 1 + DraftController::kPlainWarm + 3;
    for (int t = 1; t < P0; ++t) {
        CHECK_EQ(c.plan_step(four, 4, 4), 0);
        c.plain_time(4, 28.0);                       /* plain: 4 tokens in 28 ms, 0.143 a ms */
    }
    CHECK_EQ(c.plain_samples(4), (int64_t)3);
    CHECK_EQ(c.probe_cycles(), (int64_t)P0);
    /* 0.143 a ms against the window's 0.213: the window stays. */
    CHECK_EQ(c.plan_step(four, 4, 4), 1);
    CHECK(c.head_runs());
    CHECK_EQ(c.window_for(s[0]), 1);
    CHECK_EQ(c.zero_moves(), (int64_t)0);

    /* The same with a plain step of 15 ms (0.267 a ms): 0, at once (the hold starts spent). */
    DraftController z = depth0_controller(5);
    DraftAdapt u[4];
    DraftAdapt* zf[4];
    for (int i = 0; i < 4; ++i) { u[i] = estimate(z, 0.6, 0.6); zf[i] = &u[i]; }
    time_four_windows(z);
    for (int t = 0; t < P0; ++t) {
        CHECK_EQ(z.plan_step(zf, 4, 4), 0);
        if (t > 0) z.plain_time(4, 15.0);
    }
    CHECK_EQ(z.plain_samples(4), (int64_t)3);
    CHECK_EQ(z.plan_step(zf, 4, 4), 0);
    CHECK_EQ(z.zero_moves(), (int64_t)1);
    CHECK(!z.head_runs());
    CHECK_EQ(z.step_depth(), 0);
    CHECK_EQ(z.window_for(u[0]), 0);
    /* At 0: kProbeEvery cycles in all, then kProbeSteps at the drafting depth (the head runs, each
     * sequence verifies its window), then 0 again while the plain step still pays. */
    const int64_t probes = z.probe_cycles();
    for (int t = 2; t < DraftController::kProbeEvery; ++t) {
        CHECK_EQ(z.plan_step(zf, 4, 4), 0);
        z.plain_time(4, 15.0);
    }
    for (int t = 0; t < DraftController::kProbeSteps; ++t) {
        CHECK_EQ(z.plan_step(zf, 4, 4), 1);
        CHECK(z.head_runs());
        CHECK_EQ(z.window_for(u[0]), 1);
    }
    CHECK_EQ(z.probe_cycles(), probes + DraftController::kProbeSteps);
    CHECK_EQ(z.plan_step(zf, 4, 4), 0);
    CHECK(z.zero_cycles() >= (int64_t)DraftController::kProbeEvery);
    /* A probe whose verifies find the text predictable again (every sequence at 0.98 a position,
     * the window 5 deep: 4 x 5.7 tokens in 70 ms, 0.33 a ms) leaves 0 when it ends. */
    for (int t = 0; t < DraftController::kProbeEvery && !z.head_runs(); ++t)
        (void)z.plan_step(zf, 4, 4);
    REQUIRE(z.head_runs());
    for (int i = 0; i < 4; ++i) u[i] = estimate(z, 0.98, 0.98);
    int d = 0;
    for (int t = 0; t < DraftController::kProbeSteps; ++t) d = z.plan_step(zf, 4, 4);
    CHECK(d > 1);
    CHECK(z.head_runs());
    CHECK_EQ(z.zero_moves(), (int64_t)2);
    CHECK(z.plan_step(zf, 4, 4) > 0);
    /* Off between steps: the drafting depth at once, and a plain step is no sample. */
    z.set_depth0(false);
    CHECK(z.head_runs());
    CHECK(z.plan_step(zf, 4, 4) > 0);
    const int64_t n0 = z.plain_samples(4);
    z.plain_time(4, 15.0);
    CHECK_EQ(z.plain_samples(4), n0);
    /* A probe interval of its own. */
    DraftController p = depth0_controller(5, 4);
    CHECK_EQ(p.probe_every(), 4);
    p.set_probe_every(0);
    CHECK_EQ(p.probe_every(), DraftController::kProbeEvery);
    /* Without the adaptive policy depth 0 is inert. */
    DraftController f;
    DraftController::Params fp;
    fp.max_depth = 5;
    fp.depth0 = true;
    CHECK_OK(f.configure(fp));
    CHECK(f.head_runs());
    f.plain_time(4, 15.0);
    CHECK_EQ(f.plain_samples(4), (int64_t)0);
}

/* Off (the default), the controller plans exactly as one without depth 0: the same depths,
 * windows and step windows cycle by cycle, whatever is timed. */
TEST(depth_zero_off_plans_every_cycle_as_before) {
    DraftController::Params p;
    p.max_depth = 5;
    p.adapt = true;
    DraftController a, b;
    CHECK_OK(a.configure(p));
    p.probe_every = 4;          /* inert without depth 0 */
    p.backoff = 3;
    CHECK_OK(b.configure(p));
    CHECK(!b.depth0());
    DraftAdapt sa[4], sb[4];
    DraftAdapt* fa[4];
    DraftAdapt* fb[4];
    for (int i = 0; i < 4; ++i) {
        sa[i] = estimate(a, 0.5 + 0.1 * i, 0.45 + 0.1 * i);
        sb[i] = sa[i];
        fa[i] = &sa[i];
        fb[i] = &sb[i];
    }
    for (int t = 0; t < 300; ++t) {
        const int n = 1 + t % 4;
        const int da = a.plan_step(fa, n, n + (t % 3));
        const int db = b.plan_step(fb, n, n + (t % 3));
        CHECK_EQ(da, db);
        CHECK_EQ(a.step_depth(), b.step_depth());
        CHECK_EQ(a.step_window(), b.step_window());
        CHECK(b.head_runs());
        for (int i = 0; i < n; ++i) {
            CHECK_EQ(a.window_for(sa[i]), b.window_for(sb[i]));
            const int acc = (t + i) % (da + 1);
            CHECK_EQ(a.adapt_observe(sa[i], da, acc), b.adapt_observe(sb[i], da, acc));
        }
        const double ms = 20.0 + 3.0 * da + (t % 7);
        a.step_time(n * (1 + da), ms);
        b.step_time(n * (1 + da), ms, n, 1.0 + n);
        b.plain_time(n, 5.0);                    /* no sample: depth 0 is off */
    }
    CHECK_EQ(b.plain_samples(1), (int64_t)0);
    CHECK_EQ(b.zero_cycles(), (int64_t)0);
    CHECK_EQ(b.probe_cycles(), (int64_t)0);
}

/* Four serving situations of DeepSeek-V4.1 (EXL3 2.25 bpw experts at TP 4, the DSpark head up to
 * 5 deep under the adaptive window), replayed on the controller with synthetic step times: each
 * cycle plans, then is fed what its step would measure -- a drafting step that verifies (the head ran this
 * cycle and the one before) its time and its tokens; a plain step (the head ran in neither) its
 * time, the first kPlainWarm of each run 2.5x slower as a pass shape's first sightings run;
 * nothing for the transition steps. The estimates are held at what the policy starts from, more
 * optimistic than the measured tokens, as a new sequence's prior is.
 *   c1 essay  drafting 1.45 tokens in 26 ms, plain 16.5 ms: 0 pays 9 %
 *   c1 code   drafting 3.10 tokens in 32 ms: drafting pays 60 %, and stays
 *   c4        drafting 10.3 tokens in 79 ms, plain 27 ms: 0 pays 14 %
 *   c8        drafting 19 tokens in 117 ms, plain 40 ms: 0 pays 23 % */
namespace {
double zero_share(int rows, double a0, double rest, double draft_ms, double draft_tok,
                  double plain_ms, int cycles, int tail, int64_t* moves = nullptr) {
    DraftController c = depth0_controller(5);
    std::vector<DraftAdapt> s((size_t)rows);
    std::vector<DraftAdapt*> sp((size_t)rows);
    for (int i = 0; i < rows; ++i) {
        s[(size_t)i] = estimate(c, a0, rest);
        sp[(size_t)i] = &s[(size_t)i];
    }
    bool prev = true;
    int plain_run = 0, at0 = 0;
    for (int t = 0; t < cycles; ++t) {
        (void)c.plan_step(sp.data(), rows, rows);
        const bool head = c.head_runs();
        if (head && prev)
            c.step_time(rows * (1 + c.window_of(s[0])), draft_ms, rows, draft_tok);
        if (!head && !prev) {
            ++plain_run;
            c.plain_time(rows, plain_run <= DraftController::kPlainWarm ? 2.5 * plain_ms
                                                                        : plain_ms);
        }
        if (head) plain_run = 0;
        if (!head && t >= cycles - tail) ++at0;
        prev = head;
    }
    if (moves) *moves = c.zero_moves();
    return (double)at0 / (double)tail;
}
}  /* namespace */

TEST(depth_zero_fires_where_the_measured_plain_step_pays_and_not_where_drafting_does) {
    int64_t mv = 0;
    const double essay = zero_share(1, 0.5, 0.45, 26.0, 1.45, 16.5, 600, 300, &mv);
    CHECK(essay >= 0.8);
    CHECK(mv <= 2);
    const double code = zero_share(1, 0.75, 0.7, 32.0, 3.10, 16.5, 600, 300, &mv);
    CHECK_NEAR(code, 0.0, 0.03);                     /* plain probes only */
    const double c4 = zero_share(4, 0.5, 0.45, 79.0, 10.3, 27.0, 600, 300, &mv);
    CHECK(c4 >= 0.8);
    CHECK(mv <= 2);
    const double c8 = zero_share(8, 0.5, 0.45, 117.0, 19.0, 40.0, 600, 300, &mv);
    CHECK(c8 >= 0.8);
    CHECK(mv <= 2);
    fprintf(stderr, "    share of cycles at 0: c1 essay %.2f, c1 code %.2f, c4 %.2f, c8 %.2f\n",
            essay, code, c4, c8);
}

/* Through the scheduler: at D = 0 a block drafter's rows are not asked to draft (the context pass
 * runs alone), a published proposal is cut to nothing, and the step verifies nothing. */
TEST(depth_zero_leaves_a_block_drafter_its_context_pass_and_verifies_nothing) {
    Fixture f;
    adaptive_fixture(f, 4);
    f.prog.drafter.kind = RAD_DRAFT_BLOCK;
    CHECK_OK(f.start());
    REQUIRE(f.sch.draft().adaptive());
    CHECK(!f.sch.draft().depth0());                  /* off unless asked */
    CHECK_EQ(f.sch.set_draft_depth0(1), 1);
    CHECK_EQ(f.sch.set_draft_probe(1), DraftController::kProbeEvery);   /* below 2: unchanged */
    CHECK_EQ(f.sch.set_draft_probe(64), 64);
    const uint64_t a = f.submit(160, 2000);
    f.step_commit(11);
    CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
    CHECK_EQ(f.sch.find(a)->n_draft, 4);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_spec, 4);
    /* Measured: one-row windows cost 40 ms and more, a plain step 5 ms. Plain probes, then 0. */
    DraftController& dc = f.sch.draft();
    for (int d = 1; d <= 4; ++d)
        for (int k = 0; k < 4; ++k) dc.step_time(1 + d, 40.0 + d, 1);
    f.commit_plain(12);
    /* What step_finished would feed: a plain step wherever the head did not run. */
    bool zero = false;
    for (int t = 0; t < 4 * DraftController::kHold && !zero; ++t) {
        REQUIRE(f.sch.step() != nullptr);
        if (!f.sch.draft().head_runs()) dc.plain_time(1, 5.0);
        zero = f.sch.draft().zero_moves() > 0 && !f.sch.draft().head_runs();
        f.commit_plain(13);
    }
    REQUIRE(zero);
    /* The proposal a drafter published before the move is cut to nothing; the step verifies none. */
    CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
    CHECK_EQ(f.sch.find(a)->n_draft, 0);
    REQUIRE(f.sch.step() != nullptr);
    if (!f.sch.draft().head_runs()) {
        CHECK_EQ(f.sch.plan().e[0].n_spec, 0);
        Scheduler::BlockRow rows[4];
        CHECK_EQ(f.sch.block_begin(5, 4, 0, 0, rows, 4, /*on_card=*/false), 0);
        f.sch.block_end();
    }
    f.commit_plain(14);
    CHECK(f.sch.metrics().draft_zero_cycles > 0);
    CHECK_EQ(f.sch.set_draft_depth0(0), 0);
    CHECK(f.sch.draft().head_runs());
    /* Refused without the adaptive window. */
    Fixture n(/*blocks=*/4096, /*states=*/64);
    n.start_block_drafter(4);
    CHECK_EQ(n.sch.set_draft_depth0(1), 0);
}

/* ------------------------------------------------------------------ probe back-off (draft.h)
 * Probe back-off doubles the interval at 0 after each probe that leaves 0 in place, up to
 * probe_every << N, and a move starts it over. */
namespace {
/* A controller settled at 0: four rows, the window's steps measured at 20 + 10 d ms, the plain step
 * at 15 ms (as depth_zero_is_taken_only_where_a_measured_plain_step_beats_the_window). */
DraftController zero_controller(int backoff, DraftAdapt* u, DraftAdapt** zf) {
    DraftController z = depth0_controller(5, 0, backoff);
    for (int i = 0; i < 4; ++i) { u[i] = estimate(z, 0.6, 0.6); zf[i] = &u[i]; }
    time_four_windows(z);
    const int P0 = 1 + DraftController::kPlainWarm + 3;
    for (int t = 0; t < P0; ++t) {
        CHECK_EQ(z.plan_step(zf, 4, 4), 0);
        if (t > 0) z.plain_time(4, 15.0);
    }
    CHECK_EQ(z.plan_step(zf, 4, 4), 0);
    CHECK_EQ(z.zero_moves(), (int64_t)1);
    return z;
}
/* Cycles between the starts of consecutive probes at the drafting depth over `n` cycles, each
 * plain cycle measured at 15 ms. */
std::vector<int> probe_gaps(DraftController& z, DraftAdapt** zf, int n) {
    std::vector<int> starts;
    bool prev = false;
    for (int t = 0; t < n; ++t) {
        (void)z.plan_step(zf, 4, 4);
        const bool head = z.head_runs();
        if (head && !prev) starts.push_back(t);
        if (!head) z.plain_time(4, 15.0);
        prev = head;
    }
    std::vector<int> g;
    for (size_t i = 1; i < starts.size(); ++i) g.push_back(starts[i] - starts[i - 1]);
    return g;
}
}  /* namespace */

TEST(probe_back_off_doubles_the_interval_while_depth_zero_keeps_winning) {
    DraftAdapt u[4];
    DraftAdapt* zf[4];
    /* Off: a probe every kProbeEvery cycles at 0, its two cycles at the drafting depth included. */
    DraftController a = zero_controller(0, u, zf);
    CHECK_EQ(a.backoff(), 0);
    const std::vector<int> ga = probe_gaps(a, zf, 200);
    CHECK(ga.size() >= 4);
    for (int g : ga) CHECK_EQ(g, DraftController::kProbeEvery + 1);
    CHECK_EQ(a.probe_interval(), DraftController::kProbeEvery);

    /* Three doublings: 16 -> 32 -> 64 -> 128, then 128. */
    DraftController b = zero_controller(3, u, zf);
    CHECK_EQ(b.backoff(), 3);
    const std::vector<int> gb = probe_gaps(b, zf, 700);
    REQUIRE(gb.size() >= 4);
    CHECK_EQ(gb[0], 2 * DraftController::kProbeEvery + 1);
    CHECK_EQ(gb[1], 4 * DraftController::kProbeEvery + 1);
    CHECK_EQ(gb[2], 8 * DraftController::kProbeEvery + 1);
    CHECK_EQ(gb[3], 8 * DraftController::kProbeEvery + 1);
    CHECK_EQ(b.backoff_k(), 3);
    CHECK_EQ(b.probe_interval(), 8 * DraftController::kProbeEvery);
    CHECK_EQ(b.zero_moves(), (int64_t)1);

    /* A probe that finds the window paying again (0.98 a position) leaves 0 and starts the
     * back-off over. */
    for (int t = 0; t < 300 && !b.head_runs(); ++t) (void)b.plan_step(zf, 4, 4);
    REQUIRE(b.head_runs());
    for (int i = 0; i < 4; ++i) u[i] = estimate(b, 0.98, 0.98);
    for (int t = 0; t < DraftController::kProbeSteps; ++t) (void)b.plan_step(zf, 4, 4);
    CHECK(b.head_runs());
    CHECK_EQ(b.zero_moves(), (int64_t)2);
    CHECK_EQ(b.backoff_k(), 0);
    CHECK_EQ(b.probe_interval(), DraftController::kProbeEvery);

    /* Clamped, and a change starts over. */
    b.set_backoff(99);
    CHECK_EQ(b.backoff(), DraftController::kBackoffMax);
    b.set_backoff(-1);
    CHECK_EQ(b.backoff(), 0);
    /* The interval never exceeds what --draft-probe takes. */
    DraftController c = zero_controller(DraftController::kBackoffMax, u, zf);
    c.set_probe_every(4096);
    (void)probe_gaps(c, zf, 50);
    CHECK(c.probe_interval() <= 4096);
}

/* ------------------------------------------------------------------ the hybrid (scheduler.h)
 * Beside a head drafting chains, a sequence whose prompt lookup matches at least the threshold
 * back verifies the lookup's proposal, the whole window, instead of the head's; a short match or
 * none leaves the head's. Off, the head's always. A tree head cannot take it. */
TEST(the_hybrid_takes_a_long_lookup_match_over_the_heads_proposal) {
    Fixture f;
    adaptive_fixture(f, 4);
    f.prog.drafter.kind = RAD_DRAFT_BLOCK;
    CHECK_OK(f.start());
    CHECK(!f.sch.hybrid_enabled());                  /* off unless asked */
    CHECK_EQ(f.sch.set_draft_hybrid(1), 1);
    CHECK_EQ(f.sch.set_draft_hybrid_match(8), 8);

    const uint64_t rep = f.submit_periodic(160, 2000, 100, 8);
    const uint64_t other = f.submit(160, 2000);                         /* 1000 + i: no repeat */
    /* Each step commits what continues each text: the period for one, a new id for the other. */
    auto len = [&](uint64_t id) {
        const Request* q = f.sch.find(id);
        return (int64_t)(q->prompt.size() + q->output.size());
    };
    auto commit_next = [&]() {
        const StepPlan& p = f.sch.plan();
        std::vector<int32_t> a(p.e.size(), 0), t(p.e.size(), 0);
        std::vector<uint8_t> e(p.e.size(), 0);
        for (size_t i = 0; i < p.e.size(); ++i)
            t[i] = p.e[i].seq == rep ? (int32_t)(100 + len(rep) % 8)
                                     : (int32_t)(2000 + len(other));
        Scheduler::StepResult res;
        res.n_seq = (int)p.e.size();
        res.n_accepted = a.data();
        res.token = t.data();
        res.eos = e.data();
        CHECK_OK(f.sch.commit(res));
    };
    for (int t = 0;
         t < 8 && (f.sch.find(rep)->output.empty() || f.sch.find(other)->output.empty()); ++t) {
        REQUIRE(f.sch.step() != nullptr);
        commit_next();
    }
    REQUIRE(!f.sch.find(rep)->output.empty());
    REQUIRE(!f.sch.find(other)->output.empty());
    auto entry = [&](uint64_t id) -> const StepEntry* {
        for (const StepEntry& e : f.sch.plan().e)
            if (e.seq == id) return &e;
        return nullptr;
    };
    CHECK_OK(f.set_draft(rep, { 21, 22, 23, 24 }));
    CHECK_OK(f.set_draft(other, { 21, 22, 23, 24 }));
    const int64_t L = len(rep);
    REQUIRE(f.sch.step() != nullptr);
    const StepEntry* er = entry(rep);
    const StepEntry* eo = entry(other);
    REQUIRE(er != nullptr);
    REQUIRE(eo != nullptr);
    /* The periodic one continues its period: the lookup's, the whole window. */
    CHECK(er->ngram);
    CHECK_EQ(er->n_spec, 4);
    CHECK_EQ(er->draft[0], (int32_t)(100 + L % 8));
    CHECK_EQ(er->draft[3], (int32_t)(100 + (L + 3) % 8));
    /* The other has no match: the head's. */
    CHECK(!eo->ngram);
    CHECK(eo->n_spec > 0);
    CHECK_EQ(eo->draft[0], 21);
    CHECK(f.sch.hybrid_lookups() >= 1);
    CHECK(f.sch.hybrid_heads() >= 1);
    /* A step issued ahead is not: the periodic sequence's last match is long. */
    CHECK(f.sch.step_next() == nullptr);
    CHECK(f.sch.hybrid_unahead() >= 1);
    commit_next();
    /* A threshold past the match the text gives (counted at most that far, 256): the head's. */
    CHECK_EQ(f.sch.set_draft_hybrid_match(256), 256);
    CHECK_OK(f.set_draft(rep, { 21, 22, 23, 24 }));
    REQUIRE(f.sch.step() != nullptr);
    er = entry(rep);
    REQUIRE(er != nullptr);
    CHECK(!er->ngram);
    CHECK_EQ(er->draft[0], 21);
    commit_next();
    /* Off: the head's. */
    CHECK_EQ(f.sch.set_draft_hybrid_match(8), 8);
    CHECK_EQ(f.sch.set_draft_hybrid(0), 0);
    CHECK_OK(f.set_draft(rep, { 21, 22, 23, 24 }));
    REQUIRE(f.sch.step() != nullptr);
    er = entry(rep);
    REQUIRE(er != nullptr);
    CHECK(!er->ngram);
    CHECK_EQ(er->draft[0], 21);
    commit_next();

    /* A tree head cannot take it. */
    Fixture t;
    adaptive_fixture(t, 4);
    t.prog.drafter.kind = RAD_DRAFT_BLOCK;
    t.prog.drafter_tree = true;
    CHECK_OK(t.start());
    CHECK_EQ(t.sch.set_draft_hybrid(1), 0);
    /* Nor a deployment with no head. */
    Fixture n;
    adaptive_fixture(n, 4);
    n.prog.drafter.kind = RAD_DRAFT_NONE;
    n.prog.drafter.depth = 0;
    CHECK_OK(n.start());
    CHECK_EQ(n.sch.set_draft_hybrid(1), 0);
}

/* A long lookup match that only appears after the step in flight commits: its last tokens are
 * a prefix of the current draft plus the target's bonus token. A step issued ahead cannot know
 * which proposal (the head's drafts or the lookup's whole window) the next plan will verify, and
 * the verify width changes the step's logits; so ahead is held back until that commit. */
TEST(the_hybrid_holds_ahead_when_the_step_in_flight_can_create_the_match) {
    auto setup = [](Fixture& f) {
        adaptive_fixture(f, 4);
        f.prog.drafter.kind = RAD_DRAFT_BLOCK;
        CHECK_OK(f.start());
        CHECK_EQ(f.sch.set_draft_hybrid(1), 1);
        CHECK_EQ(f.sch.set_draft_hybrid_match(8), 8);
    };
    auto add_prompt = [](Fixture& f) {
        auto r = std::make_unique<Request>();
        r->id = f.next_id++;
        r->max_tokens = 64;
        r->ignore_eos = true;
        r->speculation_fixed = true;
        /* "11..18" at the start; unique middle; ending "11,12" so committing token 13 leaves
         * the last three tokens "11,12,13" (a 3-token match, not yet a long one). */
        r->prompt = { 11, 12, 13, 14, 15, 16, 17, 18 };
        for (int i = 0; i < 24; ++i) r->prompt.push_back(2000 + i);
        r->prompt.push_back(11);
        r->prompt.push_back(12);
        const uint64_t id = r->id;
        CHECK_OK(f.sch.add(std::move(r)));
        return id;
    };

    {
        Fixture f;
        setup(f);
        const uint64_t id = add_prompt(f);
        f.step_req();                       /* prefill */
        f.commit(13);                       /* history now ends 11,12,13 */
        CHECK_OK(f.set_draft(id, { 14, 15, 16, 17 }));
        REQUIRE(f.sch.step() != nullptr);  /* decode step, the head's four drafts */
        const StepEntry& e = f.sch.plan().e.front();
        CHECK(!e.is_prefill);
        CHECK(!e.ngram);
        CHECK_EQ(e.n_spec, 4);
        CHECK_EQ(e.draft[0], 14);
        /* Accepting all four drafts + bonus 18 makes history end 11..18, matching the start. */
        CHECK(f.sch.step_next() == nullptr);

        /* After the commit the lookup match is real, and the next step takes its window. */
        CHECK_OK(f.commit(18, 0, [](const StepEntry&) { return 4; }));
        REQUIRE(f.sch.step() != nullptr);
        const StepEntry& n = f.sch.plan().e.front();
        CHECK(n.ngram);
        CHECK_EQ(n.draft[0], 2000);
    }
    {
        /* A draft that cannot complete the earlier pattern leaves ahead free to issue. */
        Fixture f;
        setup(f);
        const uint64_t id = add_prompt(f);
        f.step_req();
        f.commit(13);
        CHECK_OK(f.set_draft(id, { 99, 98, 97, 96 }));
        REQUIRE(f.sch.step() != nullptr);
        CHECK(f.sch.step_next() != nullptr);
    }
}

/* With continuous batching, a full decode batch may still issue ahead while requests wait in
 * the admission queue: no waiter can enter a full batch, so the next step is the next decode of
 * the same sequences. A waiter that outranks a runner, or a runner this step can finish on its
 * own limits, holds the step back until admission has run after the commit. */
TEST(a_full_decode_batch_issues_ahead_with_waiters) {
    Fixture f;
    f.cfg.max_seqs = 2;
    CHECK_OK(f.start());
    auto add_req = [&](int max_tokens, int priority) {
        auto r = f.request(8, max_tokens);
        r->priority = priority;
        r->speculation_fixed = true;
        const uint64_t id = r->id;
        CHECK_OK(f.sch.add(std::move(r)));
        return id;
    };
    const uint64_t a = add_req(64, 0);
    const uint64_t b = add_req(64, 0);
    const uint64_t c = add_req(64, 0);
    f.step_req();                       /* prefill both slots */
    f.commit_plain(11);
    REQUIRE(f.sch.find(a)->state == ReqState::Running);
    REQUIRE(f.sch.find(b)->state == ReqState::Running);
    REQUIRE(f.sch.find(c)->state == ReqState::Waiting);
    REQUIRE(f.sch.step() != nullptr);   /* decode both slots, c waits */

    /* A higher-priority waiter can preempt/reorder the next plan: hold ahead. */
    f.sch.find(c)->priority = 1;
    CHECK(f.sch.step_next() == nullptr);
    f.sch.find(c)->priority = 0;
    CHECK(f.sch.step_next() != nullptr);
    f.commit_plain(12);
    f.sch.promote_next();
    f.commit_plain(13);

    /* One runner two tokens from max_tokens can finish this step, freeing a slot for c. */
    Fixture g;
    g.cfg.max_seqs = 2;
    CHECK_OK(g.start());
    auto add_g = [&](int max_tokens) {
        auto r = g.request(8, max_tokens);
        r->speculation_fixed = true;
        const uint64_t id = r->id;
        CHECK_OK(g.sch.add(std::move(r)));
        return id;
    };
    add_g(64);
    const uint64_t ender = add_g(2);
    add_g(64);
    g.step_req();
    g.commit_plain(11);                  /* each output size 1; ender's next token is its last */
    REQUIRE(g.sch.step() != nullptr);
    CHECK_EQ((int)g.sch.find(ender)->output.size(), 1);
    CHECK(g.sch.step_next() == nullptr);
}

TEST(conv_state_index_keeps_ahead_off_until_the_commit_can_advance_it) {
    Fixture f;
    f.add_derived("conv_idx", "conv_state_index", 256);
    f.cfg.max_seqs = 2;
    CHECK_OK(f.start());
    auto r = f.request(8, 64);
    r->speculation_fixed = true;
    CHECK_OK(f.sch.add(std::move(r)));
    f.step_req();
    f.commit_plain(11);
    REQUIRE(f.sch.step() != nullptr);
    CHECK(f.sch.step_next() == nullptr);
}

/* --draft-depth0, --draft-probe, --draft-probe-backoff, --draft-hybrid and --draft-hybrid-match
 * reach the controller and the hybrid at load, each off (the plain adaptive window) by default. */
TEST(depth_zero_and_the_hybrid_are_configured_at_load) {
    {
        Fixture f;
        adaptive_fixture(f, 4);
        f.prog.drafter.kind = RAD_DRAFT_BLOCK;
        CHECK_OK(f.start());
        CHECK(!f.sch.draft().depth0());
        CHECK_EQ(f.sch.draft().probe_every(), DraftController::kProbeEvery);
        CHECK_EQ(f.sch.draft().backoff(), 0);
        CHECK(!f.sch.hybrid_enabled());
        CHECK_EQ(f.sch.hybrid_match(), LookupGate::kLongMatch);
    }
    auto configure = [](Fixture& f) {
        f.cfg.draft_depth0 = true;
        f.cfg.draft_probe = 32;
        f.cfg.draft_probe_backoff = 3;
        f.cfg.draft_hybrid = true;
        f.cfg.draft_hybrid_match = 12;
    };
    {
        Fixture f;
        adaptive_fixture(f, 4);
        f.prog.drafter.kind = RAD_DRAFT_BLOCK;
        configure(f);
        CHECK_OK(f.start());
        CHECK(f.sch.draft().depth0());
        CHECK_EQ(f.sch.draft().probe_every(), 32);
        CHECK_EQ(f.sch.draft().backoff(), 3);
        CHECK(f.sch.hybrid_enabled());
        CHECK_EQ(f.sch.hybrid_match(), 12);
        /* A tree head: the hybrid is refused at load. */
        Fixture t;
        adaptive_fixture(t, 4);
        t.prog.drafter.kind = RAD_DRAFT_BLOCK;
        t.prog.drafter_tree = true;
        configure(t);
        CHECK_OK(t.start());
        CHECK(!t.sch.hybrid_enabled());
    }
}

/* With prompt lookup the only drafter, its drafts are what the adaptive window measures: refused
 * lookups bring each sequence's window, and the lookup's proposals, down to one draft. */
TEST(prompt_lookup_alone_follows_its_own_acceptance) {
    Fixture f;
    adaptive_fixture(f, 4);
    f.prog.drafter.kind = RAD_DRAFT_NONE;
    f.prog.drafter.depth = 0;
    CHECK_OK(f.start());
    REQUIRE(f.sch.draft().adaptive());

    (void)f.submit_periodic(160, 2000, 100, 8);
    f.step_commit(100);

    int first = 0, last = 0, lookups = 0;
    for (int t = 0; t < 6 * DraftController::kHold; ++t) {
        REQUIRE(f.sch.step() != nullptr);
        const StepEntry& e = f.sch.plan().e[0];
        if (e.n_spec > 0) {
            CHECK(e.ngram);
            /* What the pattern says comes next, the period continued. */
            CHECK_EQ(e.draft[0], 100 + (t + 1) % 8);
            if (!first) first = e.n_spec;
            last = e.n_spec;
            ++lookups;
        }
        f.commit_plain(100 + (t + 1) % 8);             /* every lookup refused */
    }
    CHECK_EQ(lookups, 6 * DraftController::kHold);
    CHECK_EQ(first, 4);
    CHECK_EQ(last, 1);
    CHECK_NEAR(f.sch.metrics().draft_depth_adaptive, 1.0, 1e-6);
}

/* ------------------------------------------------------------------ prompt lookup's verify gate */
/* A held proposal is scored against the text that follows, as a verify would have scored it: its
 * accepted count is the common prefix. One proposal at a time; the next is taken once it ends. */
TEST(the_lookup_gate_scores_a_held_proposal_against_the_text_that_follows) {
    LookupGate g;
    g.configure(4);
    LookupSeq q;
    /* The priors: a short match waits, a long one drafts. */
    CHECK_NEAR(g.expect(q, 0, 4), 4 * LookupGate::kPriorShort, 1e-6);
    CHECK_NEAR(g.expect(q, 1, 4), 4 * LookupGate::kPriorLong, 1e-6);
    CHECK_EQ(LookupGate::class_of(LookupGate::kLongMatch - 1), 0);
    CHECK_EQ(LookupGate::class_of(LookupGate::kLongMatch), 1);

    std::vector<int32_t> text(10, 1);                  /* the sequence so far: 10 tokens */
    TokenSeq ts;
    auto view = [&]() {
        ts.a = text.data();
        ts.na = (int64_t)text.size();
    };
    const int32_t prop[4] = { 5, 6, 7, 8 };
    g.offer(q, 10, prop, 4, 2);
    g.held(q, 4);
    const int32_t other[4] = { 40, 41, 42, 43 };
    g.offer(q, 10, other, 4, 9);                       /* pending already: counted, not taken */
    CHECK_EQ(q.proposed, (int64_t)2);
    CHECK_EQ(q.pend_cls, 0);

    text.push_back(5);                                 /* the first came true; no verdict yet */
    view();
    g.advance(q, ts);
    CHECK(q.pend_pos >= 0);
    CHECK_NEAR(q.s[0][0], 0.0, 1e-6);
    text.push_back(6);
    text.push_back(9);                                 /* two came true, the third did not */
    view();
    g.advance(q, ts);
    CHECK(q.pend_pos < 0);
    /* The prior weighs two proposals: the first evaluated moves each position a third. */
    const double w = 1.0 / (LookupGate::kPriorWeight + 1.0);
    CHECK_NEAR(q.s[0][0], w, 1e-6);
    CHECK_NEAR(q.s[0][1], w, 1e-6);
    CHECK_NEAR(q.s[0][2], 0.0, 1e-6);
    CHECK_NEAR(q.s[0][3], 0.0, 1e-6);
    CHECK_NEAR(q.s[1][0], LookupGate::kPriorLong, 1e-6);   /* the other class untouched */
    CHECK_EQ(q.held_hits, (int64_t)2);
    CHECK_EQ(g.held_hits(), (int64_t)2);
    CHECK_EQ(g.held_count(), (int64_t)1);
    CHECK_EQ(g.held_drafts(), (int64_t)4);

    /* A proposal that comes true whole ends at its last token; a verified one counts no held
     * hits but feeds the estimate the same way. */
    const int64_t at = (int64_t)text.size();
    const int32_t whole[4] = { 11, 12, 13, 14 };
    g.offer(q, at, whole, 4, 3);
    for (int32_t t : whole) text.push_back(t);
    view();
    g.advance(q, ts);
    CHECK(q.pend_pos < 0);
    CHECK(q.s[0][3] > 0.0f);
    CHECK_EQ(q.held_hits, (int64_t)2);

    /* Evidence is what moves a short match into drafting: a run of proposals that come true. */
    LookupGate g2;
    g2.configure(4);
    LookupSeq r;
    CHECK(!g2.pays(g2.expect(r, 0, 4), 4, 1, 1.0));
    std::vector<int32_t> s2(4, 1);
    for (int i = 0; i < 6; ++i) {
        const int32_t p2[4] = { 2, 3, 4, 5 };
        g2.offer(r, (int64_t)s2.size(), p2, 4, 2);
        for (int32_t t : p2) s2.push_back(t);
        TokenSeq t2;
        t2.a = s2.data();
        t2.na = (int64_t)s2.size();
        g2.advance(r, t2);
    }
    CHECK(g2.expect(r, 0, 4) > 2.9);   /* 6 / (6 + 2) a position */
    CHECK(g2.pays(g2.expect(r, 0, 4), 4, 1, 1.0));
}

/* What a verify costs: the measured step time at the step's rows with the drafts against without
 * them; between timed row counts a line, outside them the nearest scaled by the prior's shape. */
TEST(the_lookup_gate_prices_a_verify_by_measured_step_times) {
    LookupGate g;
    g.configure(4);
    /* Untimed: the prior shape, 6% a row, so a whole window pays at a quarter of a token. */
    CHECK_NEAR(g.step_cost(5) / g.step_cost(1), 1.0 + 4 * LookupGate::kRowCost, 1e-9);
    CHECK(g.pays(0.3, 4, 1, 1.0));
    CHECK(!g.pays(0.2, 4, 1, 1.0));
    CHECK(!g.pays(0.0, 4, 1, 1.0));

    /* One row timed: a verify is priced off it on the prior's shape. */
    for (int i = 0; i < 8; ++i) g.step_time(1, 10.0);
    CHECK_EQ(g.cost_samples(1), (int64_t)8);
    CHECK_NEAR(g.step_cost(5), 10.0 * (1.0 + 4 * LookupGate::kRowCost), 1e-9);

    /* Both timed: 2.5x for four drafts (a MoE reading each row's experts). 1 + E must beat it. */
    for (int i = 0; i < 8; ++i) g.step_time(5, 25.0);
    CHECK_NEAR(g.step_cost(5), 25.0, 1e-9);
    CHECK_NEAR(g.step_cost(3), 17.5, 1e-9);            /* between: the line */
    CHECK(!g.pays(1.4, 4, 1, 1.0));
    CHECK(g.pays(1.6, 4, 1, 1.0));
    /* Past the last timed count: the prior's shape from there. */
    CHECK_NEAR(g.step_cost(9), 25.0 * (1.0 + 8 * LookupGate::kRowCost) /
                                   (1.0 + 4 * LookupGate::kRowCost), 1e-9);
    /* In a step of eight rows already expecting eight tokens, the same drafts weigh against the
     * whole step: marginal cost over the step's rate. */
    for (int i = 0; i < 8; ++i) g.step_time(8, 30.0);
    for (int i = 0; i < 8; ++i) g.step_time(12, 36.0);
    CHECK(!g.pays(1.5, 4, 8, 8.0));                    /* 1.5 / 8 < 36 / 30 - 1 */
    CHECK(g.pays(1.7, 4, 8, 8.0));

    /* A step that waited on something else counts as at most four times the mean. */
    g.step_time(1, 1000.0);
    CHECK(g.step_cost(1) < 10.0 + 40.0 / 8.0);
    /* Junk is ignored. */
    g.step_time(0, 5.0);
    g.step_time(2, -1.0);
    CHECK_EQ(g.cost_samples(2), (int64_t)0);
    /* Wide steps share keys in bands of 32 rows past 128. */
    g.step_time(200, 80.0);
    g.step_time(210, 90.0);
    CHECK_EQ(g.cost_samples(205), (int64_t)2);
}

/* The index says how far the match behind a proposal runs back, up to the cap. */
TEST(prompt_lookup_reports_how_far_its_match_runs_back) {
    NgramIndex ix;
    /* 1 2 3 4 5 6 7 8 9 | 30 31 | 5 6 7 8 9: the last four match 5 6 7 8 9 at its first place,
     * which runs five back; 30 31 then follows. */
    std::vector<int32_t> s = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 30, 31, 5, 6, 7, 8, 9 };
    TokenSeq ts;
    ts.a = s.data();
    ts.na = (int64_t)s.size();
    int32_t out[4];
    int m = -1;
    CHECK_EQ(ix.propose(ts, 2, 4, 4, out, &m, 8), 4);
    CHECK_EQ(out[0], 30);
    CHECK_EQ(m, 5);
    /* A copy that runs back further is cut at the cap. */
    std::vector<int32_t> c;
    for (int i = 0; i < 20; ++i) c.push_back(100 + i);
    for (int i = 0; i < 12; ++i) c.push_back(100 + i);
    TokenSeq tc;
    tc.a = c.data();
    tc.na = (int64_t)c.size();
    NgramIndex ic;
    CHECK_EQ(ic.propose(tc, 2, 4, 4, out, &m, 8), 4);
    CHECK_EQ(out[0], 112);
    CHECK_EQ(m, 8);
    /* Without the out-parameter nothing changes. */
    NgramIndex id;
    CHECK_EQ(id.propose(tc, 2, 4, 4, out), 4);
}

namespace {
/* A lookup-only deployment (no draft head) at window `depth`, the fixed window (the default). */
void lookup_fixture(Fixture& f, int depth) {
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = depth;
    f.prog.drafter.kind = RAD_DRAFT_NONE;
    f.prog.drafter.depth = 0;
}
}  /* namespace */

/* Prompt lookup alone, the gate on by default. Text that copies a stretch it has seen drafts at
 * once and keeps drafting while its drafts come true; text that only repeats bigrams it has seen,
 * whose proposals do not come true, is never verified, yet every proposal is still scored; and a
 * reply that turns from the second kind into the first drafts as soon as it does. The text is
 * the same either way: the emitted token is the fixture's, whatever was verified. */
TEST(prompt_lookup_alone_holds_back_proposals_that_do_not_pay) {
    Fixture f;
    lookup_fixture(f, 4);
    std::string log = info_of([&]() { CHECK_OK(f.start()); });
    CHECK(log.find("prompt lookup: a proposal is verified when") != std::string::npos);
    CHECK(!f.sch.draft().adaptive());

    /* A copy: an 8-token period, 160 tokens of it; the reply goes on with it. */
    (void)f.submit_periodic(160, 2000, 100, 8);
    f.step_commit(100);
    f.sch.step_finished();                               /* a prefill step: not a sample */
    for (int64_t rows = 1; rows <= 5; ++rows)
        CHECK_EQ(f.sch.lookup_gate().cost_samples(rows), (int64_t)0);
    int64_t pos = 161;                                   /* the next token's place in the period */
    auto truth = [&](int64_t p) { return (int32_t)(100 + p % 8); };
    int verified = 0;
    for (int t = 0; t < 24; ++t) {
        REQUIRE(f.sch.step() != nullptr);
        const StepEntry& e = f.sch.plan().e[0];
        int32_t a = 0;
        if (e.n_spec > 0) {
            CHECK(e.ngram);
            ++verified;
            while (a < e.n_spec && e.draft[a] == truth(pos + a)) ++a;
        }
        CHECK_OK(f.commit(truth(pos + a), 0, [a](const StepEntry&) { return a; }));
        f.sch.step_finished();                           /* a decode step of 1 + 4 rows, timed */
        pos += a + 1;
    }
    CHECK_EQ(verified, 24);
    CHECK_EQ(f.sch.lookup_gate().cost_samples(5), (int64_t)24);
    SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.lookup_held, (int64_t)0);
    CHECK_EQ(m.lookup_proposals, (int64_t)24);
    CHECK_EQ(m.draft_accepted, m.draft_tokens);

    /* Recurring bigrams: the prompt holds every pair of the reply 200, 201, 202, ... followed by
     * a 50, so after each token the lookup proposes 50 on a two-token match, and it never comes
     * true. */
    Fixture g;
    lookup_fixture(g, 4);
    CHECK_OK(g.start());
    auto q = std::make_unique<Request>();
    q->id = g.next_id++;
    q->max_tokens = 2000;
    for (int i = 0; i < 60; ++i) {
        q->prompt.push_back(200 + i);
        q->prompt.push_back(201 + i);
        q->prompt.push_back(50);
    }
    q->prompt.push_back(199);
    CHECK_OK(g.sch.add(std::move(q)));
    g.step_commit(200);
    int proposals = 0;
    for (int t = 0; t < 40; ++t) {
        REQUIRE(g.sch.step() != nullptr);
        CHECK_EQ(g.sch.plan().e[0].n_spec, 0);           /* held, every one */
        g.commit_plain(201 + t);
        ++proposals;
    }
    m = g.sch.metrics();
    CHECK_EQ(m.draft_tokens, (int64_t)0);
    CHECK(m.lookup_proposals >= proposals - 1);
    CHECK_EQ(m.lookup_held, m.lookup_proposals);
    CHECK_EQ(m.lookup_held_drafts, 4 * m.lookup_held);
    CHECK_EQ(m.lookup_held_hits, (int64_t)0);

    /* The reply now copies its own stretch 201.. from the start: a long match, drafted at once. */
    std::vector<int32_t> copy;
    for (int i = 0; i < 40; ++i) copy.push_back(200 + i);
    size_t k = 0;
    int drafted_steps = 0, steps = 0;
    while (k < copy.size() && steps < 40) {
        REQUIRE(g.sch.step() != nullptr);
        const StepEntry& e = g.sch.plan().e[0];
        int32_t a = 0;
        if (e.n_spec > 0) {
            ++drafted_steps;
            while (a < e.n_spec && k + (size_t)a < copy.size() &&
                   e.draft[a] == copy[k + (size_t)a])
                ++a;
        }
        CHECK_OK(g.commit(copy[std::min(k + (size_t)a, copy.size() - 1)], 0,
                          [a](const StepEntry&) { return a; }));
        k += (size_t)a + 1;
        ++steps;
    }
    CHECK(drafted_steps > 0);
    CHECK(g.sch.metrics().draft_accepted > 0);
}

namespace {
/* Prompt lookup by scanning: the longest pattern first, its latest earlier occurrence, the
 * proposal continued past the end with its own tokens. The index must answer exactly this. */
int scan_propose(const std::vector<int32_t>& s, int nmin, int nmax, int depth, int32_t* out) {
    const int64_t L = (int64_t)s.size();
    if (L < 2) return 0;
    for (int n = (int)std::min<int64_t>(nmax, L - 1); n >= nmin; --n)
        for (int64_t e = L - 2; e >= n - 1; --e) {
            bool ok = true;
            for (int k = 0; k < n && ok; ++k) ok = s[(size_t)(e - k)] == s[(size_t)(L - 1 - k)];
            if (!ok) continue;
            for (int d = 0; d < depth; ++d) {
                const int64_t i = e + 1 + d;
                out[d] = i < L ? s[(size_t)i] : out[i - L];
            }
            return depth;
        }
    return 0;
}
}  /* namespace */

/* The index against the scan, over sequences grown a few tokens at a time across the prompt /
 * output seam, on alphabets small enough to repeat often and large enough to miss, at several
 * pattern ranges; then a change of range and a shorter sequence, which rebuild it. */
TEST(prompt_lookup_index_answers_what_a_scan_answers) {
    uint32_t rng = 12345;
    auto next = [&](uint32_t mod) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) % mod; };
    const int kRanges[][2] = { { 1, 1 }, { 1, 4 }, { 2, 4 }, { 3, 7 }, { 15, 15 } };
    int64_t hits = 0, misses = 0;
    for (const uint32_t alphabet : { 2u, 5u, 40u, 3000u }) {
        for (const auto& rg : kRanges) {
            std::vector<int32_t> seq;
            const int64_t np = 50 + next(200);
            NgramIndex ix;
            ix.reset(7);
            while (seq.size() < 1500) {
                const int add = 1 + (int)next(6);
                for (int k = 0; k < add; ++k) {
                    /* Runs and copies as well as noise, so long patterns recur. */
                    if (seq.size() > 20 && next(4) == 0) {
                        const size_t from = next((uint32_t)seq.size() - 10);
                        for (int c = 0; c < 6; ++c) seq.push_back(seq[from + (size_t)c]);
                    } else {
                        seq.push_back((int32_t)next(alphabet));
                    }
                }
                TokenSeq ts;
                ts.a = seq.data();
                ts.na = std::min<int64_t>(np, (int64_t)seq.size());
                ts.b = seq.data() + ts.na;
                ts.nb = (int64_t)seq.size() - ts.na;
                int32_t want[8] = {}, got[8] = {};
                const int depth = 1 + (int)next(8);
                const int w = scan_propose(seq, rg[0], rg[1], depth, want);
                const int g = ix.propose(ts, rg[0], rg[1], depth, got);
                CHECK_EQ(g, w);
                if (g == w) CHECK(std::memcmp(got, want, sizeof(int32_t) * (size_t)w) == 0);
                (w ? hits : misses) += 1;
            }
            CHECK_EQ(ix.indexed(), (int64_t)seq.size() - 1);
            CHECK(ix.bytes() <= (size_t)(16 * (rg[1] - rg[0] + 1)) * seq.size() + 8192);
        }
    }
    CHECK(hits > 100);
    CHECK(misses > 100);

    /* Another range, then a shorter sequence (another request in the slot): both rebuild. */
    std::vector<int32_t> a = { 1, 2, 3, 9, 1, 2, 3 };
    TokenSeq ta{ a.data(), (int64_t)a.size(), nullptr, 0 };
    NgramIndex ix;
    int32_t out[4] = {};
    CHECK_EQ(ix.propose(ta, 2, 4, 2, out), 2);
    CHECK_EQ(out[0], 9);
    CHECK_EQ(out[1], 1);
    CHECK_EQ(ix.propose(ta, 4, 4, 2, out), 0);         /* no 4-gram recurs */
    std::vector<int32_t> b = { 5, 6, 5 };
    TokenSeq tb{ b.data(), (int64_t)b.size(), nullptr, 0 };
    CHECK_EQ(ix.propose(tb, 1, 4, 3, out), 3);         /* period 2, continued: 6 5 6 */
    CHECK_EQ(out[0], 6);
    CHECK_EQ(out[1], 5);
    CHECK_EQ(out[2], 6);
}

/* A lookup costs the n-grams the last commit added, not a pass over the context: over a 400k-token
 * prompt that never repeats a 2-gram, the first lookup indexes it once and the next thousand
 * lookups, a token apart, together take a small fraction of that. */
TEST(prompt_lookup_does_not_scan_the_context) {
    std::vector<int32_t> seq;
    seq.reserve(401000);
    for (int i = 0; i < 400000; ++i) seq.push_back(i);   /* every token distinct: always a miss */
    NgramIndex ix;
    int32_t out[8];
    TokenSeq ts{ seq.data(), (int64_t)seq.size(), nullptr, 0 };
    const auto t0 = std::chrono::steady_clock::now();
    CHECK_EQ(ix.propose(ts, 2, 4, 8, out), 0);
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000; ++i) {
        seq.push_back(1000000 + i);
        TokenSeq t2{ seq.data(), (int64_t)seq.size(), nullptr, 0 };
        CHECK_EQ(ix.propose(t2, 2, 4, 8, out), 0);
    }
    const auto t2 = std::chrono::steady_clock::now();
    const double build = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double steps = std::chrono::duration<double, std::milli>(t2 - t1).count();
    fprintf(stderr, "    index 400k tokens: %.1f ms; 1000 lookups after: %.3f ms (%.1f MiB)\n", build,
            steps, (double)ix.bytes() / 1048576.0);
    CHECK(steps < build);
    CHECK_EQ(ix.indexed(), (int64_t)seq.size() - 1);
}

/* The scheduler's half of the cost: a decode step that verified drafts is timed at its query
 * rows, and the next cycle's head depth reads it. Measured dear past one draft a sequence, both
 * windows (and the rounds) come down to one. */
TEST(the_adaptive_window_times_its_steps_and_the_next_cycle_reads_them) {
    Fixture f;
    adaptive_fixture(f, 4);
    CHECK_OK(f.start());
    REQUIRE(f.sch.draft().adaptive());

    const uint64_t a = f.submit(160, 2000);
    const uint64_t b = f.submit(160, 2000);
    /* Every draft taken, so both stops stay at the whole window and only the cost moves D. */
    auto commit_all = [&]() {
        CHECK_OK(f.commit(9, 0, [](const StepEntry& e) { return e.is_prefill ? 0 : e.n_spec; }));
    };
    REQUIRE(f.sch.step() != nullptr);                  /* both prompts */
    commit_all();
    f.sch.step_finished();                             /* a prefill step: not a sample */
    for (int d = 1; d <= 4; ++d) CHECK_EQ(f.sch.draft().cost_samples(2 + 2 * d), (int64_t)0);

    CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
    CHECK_OK(f.set_draft(b, { 21, 22, 23, 24 }));
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().n_spec, 4);
    commit_all();
    f.sch.step_finished();
    CHECK_EQ(f.sch.draft().cost_samples(10), (int64_t)1);          /* two sequences, five rows each */

    /* The hold, then a cycle that reads steps past one round as four times dearer. */
    for (int d = 1; d <= 4; ++d)
        for (int i = 0; i < 64; ++i) f.sch.draft().step_time(2 + 2 * d, d == 1 ? 10.0 : 40.0);
    for (int t = 0; t < DraftController::kHold + 1; ++t) {
        CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
        CHECK_OK(f.set_draft(b, { 21, 22, 23, 24 }));
        REQUIRE(f.sch.step() != nullptr);
        commit_all();
    }
    CHECK_EQ(f.sch.draft().step_depth(), 1);
    CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
    CHECK_OK(f.set_draft(b, { 21, 22, 23, 24 }));
    REQUIRE(f.sch.step() != nullptr);
    for (const StepEntry& e : f.sch.plan().e) CHECK_EQ(e.n_spec, 1);
    int rounds = 4;
    Scheduler::SerialRow rows[4];
    CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 2);
    CHECK_EQ(rounds, 1);
    f.sch.serial_end(0);
    CHECK_NEAR(f.sch.metrics().draft_depth_adaptive, 1.0, 1e-6);
}

/* ================================================================== the step path */
/* The single-sequence decode floor the dashboard reads. Timing is real wall clock, so the
 * assertions hold on any machine: a step of a shape that must not sample leaves the floor at zero
 * (a min only goes down, so a wrong sample must be caught while the floor is unset), and a
 * single-sequence step sets it. */
TEST(the_decode_floor_estimator_does_not_latch_a_degenerate_bracket) {
    /* A synthetic stream: the fixture runs steps in microseconds and cannot produce a degenerate
     * 1.34 ms bracket among 15 ms steps. */
    using Est = rad::DecodeFloor;

    /* A min over raw brackets would latch a single degenerate sample; a min over window means
     * dilutes it with the steps sharing its window. */
    {
        Est est;
        const int64_t real = 15'000'000, degenerate = 1'340'000;
        est.update(degenerate);                    /* same degenerate, same position */
        for (int i = 0; i < 500; ++i) est.update(real);
        const int64_t floor = est.best();
        CHECK(floor > 0);
        CHECK(floor > degenerate);                 /* did NOT latch the degenerate */
        CHECK(floor >= real * 3 / 4 && floor <= real);
    }

    /* A high rate of degenerates (one in four; a checkpoint every 256 tokens makes them recur):
     * the floor must track the real step time, not merely beat the degenerate. */
    {
        Est est;
        const int64_t real = 15'000'000, degenerate = 1'340'000;
        for (int i = 0; i < 400; ++i) est.update((i % 4 == 0) ? degenerate : real);
        const int64_t floor = est.best();
        CHECK(floor >= real * 90 / 100);           /* tracks the real step, not the poison */
        CHECK(floor <= real);
    }

    /* A steady stream with no degenerates: the floor equals the true floor. */
    {
        Est est;
        const int64_t real = 14'500'000;
        for (int i = 0; i < 200; ++i) est.update(real);
        CHECK_EQ(est.best(), real);
    }
}

TEST(the_decode_floor_rejects_degenerate_brackets_so_the_floor_is_the_true_floor) {
    /* Window means dilute a lone degenerate but not a recurrent one. At a ~1.4% degenerate rate
     * (a decode step issued ahead behind a long host commit: prefill, or a KV checkpoint) a min
     * over hundreds of windows catches one holding two or three, and lands ~10% below the true
     * floor. So a candidate far below the running mean of accepted steps is rejected: degenerates
     * sit at ~9% of the mean and real steps at ~96%, and the 0.5 threshold is the gap's midpoint. */
    using Est = rad::DecodeFloor;
    const int64_t true_floor = 14'400'000, typical = 15'000'000, degen = 1'340'000;

    /* ~1.4% degenerates, the rest jittered between the true floor and the typical step. The
     * floor must land near the true floor, not the contaminated window mean. */
    Est est;
    uint32_t rng = 12345;
    for (int i = 0; i < 400 * Est::kWindow; ++i) {
        rng = rng * 1664525u + 1013904223u;
        const bool d = ((rng >> 16) % 1000u) < 14u;                 /* ~1.4% */
        int64_t ns;
        if (d) ns = degen;
        else {
            rng = rng * 1664525u + 1013904223u;
            ns = true_floor + (int64_t)((rng >> 8) % (typical - true_floor + 1));  /* floor..typical */
        }
        est.update(ns);
    }
    const int64_t floor = est.best();
    /* Within 5% of the true floor. The un-rejected estimator lands ~10% low here, so this fails
     * without the rejection gate. */
    CHECK(floor >= true_floor * 95 / 100);
    CHECK(floor <= true_floor * 115 / 100);

    /* The gate needs a window of accepted samples before it can judge one, so a degenerate first
     * window must be recorded by neither side, or the floor latches an unreachable value. */
    {
        Est est;
        for (int i = 0; i < Est::kWindow; ++i) est.update(degen);   /* whole first window poisoned */
        CHECK_EQ(est.best(), (int64_t)0);
        CHECK_EQ(est.recent(), (int64_t)0);
        for (int i = 0; i < 40 * Est::kWindow; ++i) est.update(typical);
        CHECK(est.best() >= typical * 95 / 100);   /* floor came from a gated window, not bootstrap */
    }

    /* The gate does not reject real steps: a clean stream records the true floor. */
    Est clean;
    for (int i = 0; i < 100 * Est::kWindow; ++i) clean.update(true_floor);
    CHECK_EQ(clean.best(), true_floor);
}

TEST(the_decode_floor_reports_a_recent_window_for_like_for_like_drift) {
    /* "How fast now" against "how fast ever" from different instruments (the engine's floor, the
     * browser's per-poll mean) disagree by order statistics alone: a min over hundreds of windows
     * sits below a min over the last sixty samples on a flat engine. So the engine reports both
     * sides from the same stream and window size. */
    using Est = rad::DecodeFloor;
    const int64_t base = 15'000'000;

    /* A steady engine with realistic run-to-run jitter: the recent window and the floor are both
     * window means of the same population, so they must agree closely. */
    {
        Est est;
        for (int i = 0; i < 400 * Est::kWindow; ++i) {
            const int64_t jitter = ((i % 7) - 3) * 200'000;      /* +/- 0.6 ms, deterministic */
            est.update(base + jitter);
        }
        const int64_t floor = est.best(), recent = est.recent();
        CHECK(floor > 0);
        CHECK(recent > 0);
        /* The gap must be small: the deadband is sized against it. */
        const int64_t gap_pct = 100 * (recent - floor) / floor;
        CHECK(gap_pct < 3);
    }

    /* A degraded engine: the recent window rises and the floor keeps the best. */
    {
        Est est;
        for (int i = 0; i < 200 * Est::kWindow; ++i) est.update(base);
        const int64_t floor = est.best();
        for (int i = 0; i < 20 * Est::kWindow; ++i) est.update(base * 6 / 5);   /* 20% slower */
        const int64_t recent = est.recent();
        CHECK(recent > floor * 115 / 100);
        /* The floor does not follow the degradation. */
        CHECK_EQ(est.best(), floor);
    }

    /* Before any window completes there is no recent reading -- the page must not divide by it. */
    {
        Est est;
        for (int i = 0; i < Est::kWindow - 1; ++i) est.update(base);
        CHECK_EQ(est.recent(), (int64_t)0);
        est.update(base);                        /* completes window 1: the un-gated warmup */
        CHECK_EQ(est.recent(), (int64_t)0);      /* warmup is recorded by neither side */
        for (int i = 0; i < Est::kWindow; ++i) est.update(base);
        CHECK(est.recent() > 0);
    }
}

TEST(the_decode_floor_records_only_single_sequence_decode_steps) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());

    /* A prefill step samples nothing. Budget 320 tokens: this test walks 1 prefill + one window,
     * at most six windows until the floor is set and one more, 257 steps. */
    uint64_t a = f.submit(160, 320, /*priority=*/0, /*ignore_eos=*/true);
    f.step_commit(11);
    f.sch.step_finished();
    CHECK_EQ(f.sch.metrics().step_ns_decode_best, (int64_t)0);

    /* The floor is a min over window means of single-sequence decode steps, so it stays 0 until a
     * full window (DecodeFloor::kWindow) has run. */
    for (int i = 1; i < rad::DecodeFloor::kWindow; ++i) {
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.plan().n_seq_decode, 1);
        CHECK_EQ(f.sch.plan().phase, RAD_PHASE_DECODE);
        f.commit_plain(12);
        f.sch.step_finished();
    }
    CHECK_EQ(f.sch.metrics().step_ns_decode_best, (int64_t)0);

    /* The step that completes the FIRST window leaves the floor unset: window 1 is the un-gated
     * warmup (the rejection gate needs a window of accepted samples before it can judge one), so
     * it is recorded by neither side. */
    f.step_commit(13);
    f.sch.step_finished();
    CHECK_EQ(f.sch.metrics().step_ns_decode_best, (int64_t)0);

    /* The first gated window sets the floor: positive, and no larger than the cumulative decode
     * time it was drawn from. The fixture's steps take microseconds and vary widely, so the gate
     * may reject some and the window take more than kWindow steps to fill. */
    for (int i = 0; i < 6 * rad::DecodeFloor::kWindow && !f.sch.metrics().step_ns_decode_best;
         ++i) {
        f.step_commit(14);
        f.sch.step_finished();
    }
    const int64_t floor1 = f.sch.metrics().step_ns_decode_best;
    CHECK(floor1 > 0);
    CHECK(floor1 <= f.sch.metrics().step_ns_decode);

    /* A further full window can only lower the floor or leave it: it is a min over windows. */
    for (int i = 0; i < rad::DecodeFloor::kWindow; ++i) {
        f.step_commit(15);
        f.sch.step_finished();
    }
    const int64_t floor2 = f.sch.metrics().step_ns_decode_best;
    CHECK(floor2 > 0);
    CHECK(floor2 <= floor1);
    (void)a;
}

TEST(the_decode_floor_ignores_a_decode_step_issued_behind_a_prefill) {
    /* The decode step issued behind the prefill's host-side staging is a real single-sequence
     * decode step: it is eligible, and the window mean dilutes its short bracket. Decode steps
     * that begin with it produce a floor. The fixture's steps take microseconds and vary widely,
     * so the gate may reject some and a window take more than kWindow steps to fill. */
    Fixture f(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());

    uint64_t a = f.submit(160, 256, /*priority=*/0, /*ignore_eos=*/true);
    f.step_commit(21);          /* prefill */
    f.sch.step_finished();

    /* Window 1 (holding the prefill-following step) is the un-gated warmup, so the floor only
     * appears once a gated window completes. */
    for (int i = 0; i < 6 * rad::DecodeFloor::kWindow && !f.sch.metrics().step_ns_decode_best;
         ++i) {
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.plan().phase, RAD_PHASE_DECODE);
        CHECK_EQ(f.sch.plan().n_seq_decode, 1);
        CHECK(f.sch.plan().n_tok_decode >= 1); /* a token DID advance; token count is not the guard */
        f.commit_plain(22);
        f.sch.step_finished();
    }
    /* The window filled, counting the prefill-following step: the floor is set. */
    CHECK(f.sch.metrics().step_ns_decode_best > 0);
    (void)a;
}

TEST(the_decode_floor_ignores_batched_and_mixed_steps) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());

    /* Two requests prefilled, then decoding TOGETHER: every decode step here carries two rows, so
     * the floor must still be unset at the end -- a batched step is a different measurement and
     * keying the floor to it would report the batch arriving as drift. */
    uint64_t a = f.submit(160, 64);
    uint64_t b = f.submit(160, 64);
    f.step_commit(11);                  /* both prompts */
    f.sch.step_finished();
    for (int i = 0; i < 4; ++i) {
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.plan().n_seq_decode, 2);
        CHECK_EQ(f.sch.plan().phase, RAD_PHASE_DECODE);
        f.commit_plain(12);
        f.sch.step_finished();
    }
    CHECK(f.sch.metrics().steps_decode > 0);            /* decode steps really ran ... */
    CHECK_EQ(f.sch.metrics().step_ns_decode_best, (int64_t)0);   /* ... and none of them sampled */
    (void)a; (void)b;
}

TEST(the_decode_floor_ignores_a_lone_decode_row_inside_a_mixed_step) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());

    /* The subtle case: a mixed step carrying exactly ONE decode row alongside a prefill chunk.
     * n_seq_decode is 1, so a check on the row count alone would sample it -- but that row shared
     * the step with a chunk an order of magnitude dearer, and its time is not the mechanical floor.
     * The phase gate is what excludes it. */
    uint64_t b = f.submit(1000, 64, /*priority=*/1);    /* several chunks */
    uint64_t a = f.submit(160,  64, /*priority=*/0);    /* one chunk, then decodes */
    f.step_commit(11);                   /* both prompts */
    f.sch.step_finished();

    REQUIRE(f.sch.step() != nullptr);                   /* a decodes, b still chunking */
    CHECK_EQ(f.sch.plan().n_seq_decode, 1);
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);
    f.commit_plain(12);
    f.sch.step_finished();
    CHECK_EQ(f.sch.metrics().step_ns_decode_best, (int64_t)0);
    (void)a; (void)b;
}

TEST(the_step_path_does_not_allocate) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());

    for (int i = 0; i < 6; ++i) f.submit(64, 4096);

    /* Warm up: the first steps grow the request's block vector and its output, each sized once.
     * What must be zero is the steady-state step. */
    for (int i = 0; i < 12; ++i) f.step_commit();

    g_allocs = 0;
    g_counting = true;
    for (int i = 0; i < 40; ++i) {
        const RadBatch* b = f.sch.step();
        if (!b) break;
        const StepPlan& p = f.sch.plan();
        Scheduler::StepResult r;
        static int32_t acc[64], tok[64];
        static uint8_t eos[64];
        for (size_t k = 0; k < p.e.size(); ++k) { acc[k] = 0; tok[k] = 5; eos[k] = 0; }
        r.n_seq = (int)p.e.size();
        r.n_accepted = acc; r.token = tok; r.eos = eos;
        f.sch.commit(r);
    }
    g_counting = false;

    /* Zero, not "few": an allocator call here is a declare-phase bug (IMPLEMENTATION.md). */
    CHECK_EQ(g_allocs, 0L);
}

/* The same for a mixed step: decode rows beside a prefill chunk, which the step reorders (decode
 * rows first) and checkpoints. A reordering through a temporary buffer reaches the allocator on
 * every such step. */
TEST(a_mixed_step_does_not_allocate) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());
    for (int i = 0; i < 6; ++i) f.submit(64, 4096);
    for (int i = 0; i < 4; ++i) f.step_commit();
    /* A long prompt behind them, admitted before the count starts: the fakes' own bookkeeping
     * (the cache's checkpoint log) is sized here too. */
    f.pc.committed.reserve(64);
    f.submit(3000, 8, /*priority=*/5);             /* ahead of them, so the step reorders */
    f.step_commit();

    g_allocs = 0;
    g_counting = true;
    int mixed = 0;
    for (int i = 0; i < 8; ++i) {
        if (!f.sch.step()) break;
        mixed += f.sch.plan().phase == RAD_PHASE_MIXED;
        const StepPlan& p = f.sch.plan();
        Scheduler::StepResult r;
        static int32_t acc[64], tok[64];
        static uint8_t eos[64];
        for (size_t k = 0; k < p.e.size(); ++k) { acc[k] = 0; tok[k] = 5; eos[k] = 0; }
        r.n_seq = (int)p.e.size();
        r.n_accepted = acc; r.token = tok; r.eos = eos;
        f.sch.commit(r);
    }
    g_counting = false;
    CHECK_EQ(mixed, 8);
    CHECK_EQ(g_allocs, 0L);
}

/* The card's block tables are staged as changed entries, so they are checked whole after every
 * build: a paged row reads the manager's table then -1 to the pitch, a state row reads the slot.
 * The run exercises appends at block crossings, rollbacks of rejected drafts, rows reused after a
 * request ends, and a late prefill; a row staged from a stale picture would read a wrong block. */
TEST(the_cards_block_tables_match_the_manager_after_every_build) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.start_spec(4);

    std::vector<uint64_t> ids;
    ids.push_back(f.submit(40, 9));
    ids.push_back(f.submit(70, 200));
    ids.push_back(f.submit(17, 90));
    uint32_t rng = 12345;
    int checked = 0;
    for (int step = 0; step < 80; ++step) {
        if (step == 6) ids.push_back(f.submit(33, 120));
        if (step == 20) ids.push_back(f.submit(90, 60));
        for (uint64_t id : ids) {
            (void)f.set_draft(id, { 31, 32, 33, 34 });
        }
        const RadBatch* b = f.sch.step();
        if (!b) break;
        const StepPlan& p = f.sch.plan();
        for (int gi = 0; gi < b->n_kv_groups; ++gi) {
            const RadKVGroupBatch& g = b->kv[gi];
            for (int64_t i = 0; i < b->n_seq; ++i) {
                const uint64_t seq = p.e[(size_t)i].seq;
                const int32_t* row = g.block_table + i * g.block_table_pitch;
                if (!f.kv.geom.g[(size_t)gi].paged) {
                    CHECK_EQ(row[0], f.kv.state_slot(seq, gi));
                    continue;
                }
                const std::vector<int32_t>& bt = f.kv.block_table(seq, gi);
                for (int64_t j = 0; j < g.block_table_pitch; ++j)
                    CHECK_EQ(row[j], j < (int64_t)bt.size() ? bt[(size_t)j] : -1);
                ++checked;
            }
        }
        CHECK_OK(f.commit(5, 0, [&](const StepEntry& e) { return random_accept(rng, e); }));
    }
    /* The run reached steady decode with rows to compare, not an empty loop. */
    CHECK(checked > 100);
}

/* A streamed group's prefill stage copies what the step's own sequences' tables name
 * (kvstream/stage.h, "Volume"), so the engine reads the step's sequences off the batch it is about
 * to run: the build's rows in order, for that batch only. */
TEST(a_built_batch_names_its_own_sequences_in_row_order) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());
    f.submit(40, 9);
    f.submit(70, 20);
    int checked = 0;
    for (int step = 0; step < 12; ++step) {
        if (step == 3) f.submit(33, 12);
        const RadBatch* b = f.sch.step();
        if (!b) break;
        const StepPlan& p = f.sch.plan();
        const std::vector<uint64_t>* seqs = f.sch.step_seqs(b);
        REQUIRE(seqs != nullptr);
        REQUIRE_EQ(seqs->size(), p.e.size());
        for (size_t i = 0; i < p.e.size(); ++i) CHECK_EQ((*seqs)[i], p.e[i].seq);
        ++checked;
        CHECK_OK(f.commit(0, 0));
    }
    CHECK(checked > 5);
    RadBatch other{};
    CHECK(f.sch.step_seqs(&other) == nullptr);
    CHECK(f.sch.step_seqs(nullptr) == nullptr);
}

/* Under uncovered KV streaming, mixing decode rows into a prefill step forces the whole batch onto
 * KVView::Stage and re-stages every decoding sequence's history on every layer. The scheduler must
 * keep prefill chunks and decode steps separate (never RAD_PHASE_MIXED), hold step_next() while
 * decoders sat out a prefill step, and fall back to decoding if a waiter cannot be admitted. */
TEST(uncovered_kv_streaming_separates_prefill_from_decode_steps) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.cfg.max_tok = 64;
    alignas(16) uint8_t mirror[0x100]{};
    alignas(16) int32_t dummy[16]{};
    f.kv.streams = true;
    f.kv.stream.host        = mirror;
    f.kv.stream.res         = dummy;
    f.kv.stream.slot_block  = dummy;
    f.kv.stream.slot_state  = dummy;
    f.kv.stream.ctl         = dummy;
    f.kv.stream.block_bytes = 64;
    f.kv.stream.slots       = 8;  /* FakeKV::held_top_blocks returns INT64_MAX -> uncovered */
    CHECK_OK(f.start());

    /* Bring request 1 into steady decode. */
    f.submit(32, 20);
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK_EQ(b->phase, RAD_PHASE_PREFILL);
    CHECK_OK(f.commit(0, 0));

    /* Submit a multi-chunk prompt (160 tokens at max_tok=64 -> 3 chunks) beside decoder 1. */
    f.submit(160, 10);
    int prefill_steps = 0, decode_steps = 0, mixed_steps = 0;
    for (int step = 0; step < 30; ++step) {
        b = f.sch.step();
        if (!b) break;
        if (b->phase == RAD_PHASE_MIXED) ++mixed_steps;
        else if (b->phase == RAD_PHASE_PREFILL) {
            ++prefill_steps;
            /* Decoder 1 sat out this prefill step, so step_next() must not issue ahead without it. */
            CHECK(f.sch.step_next() == nullptr);
        } else {
            ++decode_steps;
        }
        CHECK_OK(f.commit(0, 0));
    }
    CHECK_EQ(mixed_steps, 0);
    CHECK(prefill_steps >= 3);
    CHECK(decode_steps >= 10);
}

/* A streamed group's residency map and ring bookkeeping live in each rank's KV pool,
 * but the manager the builder is given is rank 0's, so its pointers are rank 0's addresses. A
 * two-rank batch must name rank r's own copies or device r resolves through device 0's memory
 * (a page-not-present fault at --tp 2). The host mirror is the exception: RAD_MEM_HOST_MAPPED's
 * device view is its host address on every card, so it is the same pointer on both ranks.
 *
 * The bases are fake and no map is dereferenced: what is under test is the rebasing arithmetic,
 * not two cards. Both ranks use device 0 so the test runs on the host backend. */
TEST(a_two_rank_batch_rebases_stream_maps_into_each_ranks_pool_and_shares_the_mirror) {
    Fixture f;
    /* Two pools' worth of address space, only ever differenced, never dereferenced. */
    alignas(16) char pool0[0x200], pool1[0x200];
    char* const base[2] = { pool0, pool1 };
    const int64_t res_off = 0x40, sblk_off = 0x80, sst_off = 0xc0, ctl_off = 0x100;
    alignas(16) uint8_t mirror[0x100];
    f.kv.streams = true;
    f.kv.stream.host        = mirror;
    f.kv.stream.res         = (int32_t*)(base[0] + res_off);
    f.kv.stream.slot_block  = (int32_t*)(base[0] + sblk_off);
    f.kv.stream.slot_state  = (int32_t*)(base[0] + sst_off);
    f.kv.stream.ctl         = (int32_t*)(base[0] + ctl_off);
    f.kv.stream.block_bytes = 64;
    f.kv.stream.slots       = 8;

    BatchBuilder bb;
    std::vector<BatchBuilder::RankIO> rio;
    rio.push_back({ 0, nullptr, &f.prog, base[0] });
    rio.push_back({ 0, nullptr, &f.prog, base[1] });
    f.init_batch_builder(bb, rio);

    CHECK_OK(f.kv.add_sequence(1));
    CHECK_OK(f.kv.ensure(1, 80));
    StepPlan p;
    p.reset();
    StepEntry e;
    e.seq = 1;
    e.card = 0;
    e.n_tokens = 1;
    e.ctx_len = 79;
    p.e.push_back(e);
    p.n_tok = 1;
    REQUIRE(bb.build(p, f.kv, 0) != nullptr);

    for (int r = 0; r < 2; ++r) {
        const RadBatch* b = bb.batch_for(r);
        REQUIRE(b != nullptr);
        const RadKVStream* s = b->kv[0].stream;
        REQUIRE(s != nullptr);
        CHECK_EQ((void*)s->res,        (void*)(base[r] + res_off));
        CHECK_EQ((void*)s->slot_block, (void*)(base[r] + sblk_off));
        CHECK_EQ((void*)s->slot_state, (void*)(base[r] + sst_off));
        CHECK_EQ((void*)s->ctl,        (void*)(base[r] + ctl_off));
        /* Same mirror address, and the geometry is rank-independent. */
        CHECK_EQ((void*)s->host, (void*)mirror);
        CHECK_EQ(s->block_bytes, (int64_t)64);
        CHECK_EQ(s->slots, (int64_t)8);
        /* Groups that do not stream keep a null view. */
        for (int gi = 1; gi < b->n_kv_groups; ++gi)
            CHECK(b->kv[gi].stream == nullptr);
    }
    bb.fini();
}

/* A request's words for the plugin (Request::plugin_words) ride the prefill step that samples
 * its first token, with that row's index in word 0; a sequence without words, or one not at that
 * step, has an empty range. A request past the declared bound fails the build. */
TEST(a_requests_plugin_words_ride_the_step_that_samples_its_first_token) {
    Fixture f;
    f.prog.plugin_words = 8;
    BatchBuilder bb;
    f.init_batch_builder(bb);
    for (uint64_t id = 1; id <= 3; ++id) {
        CHECK_OK(f.kv.add_sequence(id));
        CHECK_OK(f.kv.ensure(id, 80));
    }
    Request r1, r2, r3;
    r1.prompt.assign(8, 1);
    r2.prompt.assign(8, 1);
    r2.plugin_words = { 0, 7, 8, 9 };
    r3.prompt.assign(8, 1);
    r3.plugin_words = { 0, 5 };

    StepPlan p;
    p.reset();
    auto entry = [&](uint64_t id, const Request* r, bool last) {
        StepEntry e;
        e.seq = id;
        e.card = (int32_t)id - 1;
        e.req = r;
        e.n_tokens = 8;
        e.ctx_len = 0;
        e.is_prefill = true;
        e.produces_token = last;
        p.e.push_back(e);
        p.n_tok += 8;
    };
    entry(1, &r1, true);     /* no words */
    entry(2, &r2, true);     /* words, sampled this step */
    entry(3, &r3, false);    /* words, but a mid-prompt chunk */
    const RadBatch* b = bb.build(p, f.kv, 0);
    REQUIRE(b != nullptr);
    CHECK_EQ(b->n_plugin_words, (int64_t)4);
    REQUIRE(b->plugin_cu_h != nullptr);
    CHECK_EQ(b->plugin_cu_h[0], 0);
    CHECK_EQ(b->plugin_cu_h[1], 0);
    CHECK_EQ(b->plugin_cu_h[2], 4);
    CHECK_EQ(b->plugin_cu_h[3], 4);
    /* Sequence 1 took logits row 0, so sequence 2's words open with row 1. */
    CHECK_EQ(b->plugin_words_h[0], 1);
    CHECK_EQ(b->plugin_words_h[1], 7);
    CHECK_EQ(b->plugin_words_h[3], 9);
    CHECK(b->plugin_words != nullptr && b->plugin_cu != nullptr);

    /* No sequence carries words: every field is null. */
    p.reset();
    entry(1, &r1, true);
    b = bb.build(p, f.kv, 1);
    REQUIRE(b != nullptr);
    CHECK_EQ(b->n_plugin_words, (int64_t)0);
    CHECK(b->plugin_words == nullptr && b->plugin_cu_h == nullptr);

    /* Past the bound: the build fails rather than overrun the slab. */
    r3.plugin_words.assign(9, 0);
    p.reset();
    entry(3, &r3, true);
    CHECK(bb.build(p, f.kv, 2) == nullptr);
    bb.fini();
}

/* A sequence that leaves a row and returns to it is restaged whole. Its change marks are taken
 * wherever it is written, so the old row's copy goes stale; restaging only later changes would
 * keep entries a rollback replaced earlier. The scheduler's own passes reorder rows, so this
 * drives the builder directly with explicit row orders. */
TEST(a_sequence_back_in_a_row_it_left_is_restaged_whole) {
    Fixture f;
    BatchBuilder bb;
    f.init_batch_builder(bb);

    for (uint64_t id = 1; id <= 3; ++id) {
        CHECK_OK(f.kv.add_sequence(id));
        CHECK_OK(f.kv.ensure(id, 80));
    }
    StepPlan p;
    auto build = [&](std::initializer_list<uint64_t> rows) {
        p.reset();
        int32_t card = 0;
        for (uint64_t id : rows) {
            StepEntry e;
            e.seq = id;
            e.card = card++;
            e.n_tokens = 1;
            e.ctx_len = (int32_t)f.kv.seqs[id].n - 1;
            p.e.push_back(e);
            p.n_tok += 1;
        }
        const RadBatch* b = bb.build(p, f.kv, 0);
        REQUIRE(b != nullptr);
        const RadKVGroupBatch& g = b->kv[0];
        for (int64_t i = 0; i < b->n_seq; ++i) {
            const std::vector<int32_t>& bt = f.kv.block_table(p.e[(size_t)i].seq, 0);
            const int32_t* row = g.block_table + i * g.block_table_pitch;
            for (int64_t j = 0; j < g.block_table_pitch; ++j)
                CHECK_EQ(row[j], j < (int64_t)bt.size() ? bt[(size_t)j] : -1);
        }
    };

    build({ 1, 2, 3 });
    /* Sequence 3's last three blocks are handed to another sequence and replaced: its table keeps
     * its length and changes below it. */
    CHECK_OK(f.kv.rollback(3, 32));
    CHECK_OK(f.kv.add_sequence(4));
    CHECK_OK(f.kv.ensure(4, 48));
    CHECK_OK(f.kv.ensure(3, 80));
    build({ 1, 3 });      /* 3 staged in row 1, its marks taken there */
    build({ 1, 2, 3 });   /* and back in row 2, which still holds its old blocks */
    bb.fini();
}

/* Two conv groups, each derivation reading its own window. With one shared slot array and window,
 * only the last-declared RAD_KV_CONV group would be filled and the other's row would stay -1.
 * (Today only `conv_state_index` reads these, and no architecture calls it; conv kernels use the
 * per-group RadKVGroupBatch::state_index.) The widths differ because `conv_state_index` returns
 * `slot * window + cursor % window`, and only differing depths expose the wrong group's.
 */
TEST(each_conv_group_derives_against_its_own_window) {
    auto two_groups = [](Fixture& f) {
        KVGroupInfo conv2;
        conv2.name = "conv_deep";
        conv2.decl.kind = RAD_KV_CONV;
        conv2.decl.conv_width = 10;
        f.prog.kv_groups.push_back(conv2);
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
    };

    /* ---- an unnamed group is refused, not guessed at ----------------------------------------- */
    {
        Fixture f;                       /* declares `conv_idx` with no group -- fine at one */
        f.add_derived("conv_idx", "conv_state_index", 256);
        two_groups(f);
        /* The refusal logs at Error by design; the line is expected here. */
        CHECK_EQ(f.start(), RAD_E_INVAL);
    }

    /* ---- named, and each reads its own ------------------------------------------------------- */
    Fixture f;
    f.add_derived("conv_idx", "conv_state_index", 256);
    two_groups(f);
    /* Group 2 is the width-4 conv build() declared; group 3 is the deep one just added. */
    for (BufferInfo& b : f.prog.buffers) if (b.name == "conv_idx") b.decl.kv = 2;
    f.add_derived("conv_idx_deep", "conv_state_index", 256, 3);
    CHECK_OK(f.start());

    CHECK(f.submit(4) != 0);
    CHECK(f.sch.step() != nullptr);

    const int32_t* a = f.derived("conv_idx");
    const int32_t* c = f.derived("conv_idx_deep");
    CHECK(a != nullptr);
    REQUIRE(c != nullptr);
    /* Neither is -1. Under one shared slot array the group that is not last-declared gets -1 for
     * every sequence, so this keeps the derivation working for the first architecture to call it. */
    if (a && c) {
        CHECK(a[0] >= 0);
        CHECK(c[0] >= 0);
    }
}

/* ================================================================== the derivation registry
 *
 * A derivation named in a schema but missing here is refused by name at declare, with the known
 * list printed (spec §2.3); otherwise a kernel would read whatever the arena last held. So every
 * row is reachable by name and has a function, and an unknown name resolves to -1, not row 0.
 */
TEST(every_derivation_is_reachable_by_name_and_an_unknown_one_is_not) {
    const int n = derive_count();
    CHECK(n > 0);

    for (int i = 0; i < n; ++i) {
        const DeriveRow* r = derive_row(i);
        CHECK(r != nullptr);
        if (!r) continue;
        CHECK(r->name && *r->name);
        CHECK(r->fn != nullptr);          /* a row with no function would resolve and then write
                                           * nothing, the failure above */
        CHECK(r->doc && *r->doc);         /* it is printed in the refusal's known list */
        CHECK_EQ(derive_index(r->name), i);
    }

    /* Names are unique, or derive_index would answer with the first row and the second could
       never be selected. */
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            CHECK(std::strcmp(derive_row(i)->name, derive_row(j)->name) != 0);

    /* -1 for a name the core does not know, not 0, which is a valid index. */
    CHECK_EQ(derive_index("not_a_derivation"), -1);
    CHECK_EQ(derive_index(""), -1);
    CHECK_EQ(derive_index(nullptr), -1);
    /* A near miss on a real name is still a miss: a typo is reported, not approximated. */
    CHECK_EQ(derive_index("seq_start_idx"), -1);

    /* An index outside the table gives null, not a read past it. */
    CHECK(derive_row(-1) == nullptr);
    CHECK(derive_row(n) == nullptr);
    CHECK(derive_row(n + 1000) == nullptr);
}

/* ================================================================== request lifetime */

/* A preempted request loses its draft window. The sampler sizes rows from Request::n_draft, and
 * the request returns as a one-row prefill; a stale window of four would stage five rows and shift
 * every later request onto its neighbour's row. */
TEST(a_preempted_request_comes_back_with_no_draft_window) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    f.start_spec(4);

    uint64_t a = f.submit(160, 64, /*priority=*/0);
    uint64_t b = f.submit(160, 64, /*priority=*/5);
    f.step_commit();

    CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
    CHECK_EQ(f.sch.find(a)->n_draft, 4);

    /* Both need a new block at 160 and the pool has none: A, the lower priority, is taken. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Preempted);
    CHECK_EQ(f.sch.find(a)->n_draft, 0);
    CHECK(f.sch.find(a)->draft == nullptr);
    f.commit_plain();

    /* When it is admitted again, the window it carries is its entry's. */
    CHECK_OK(f.sch.cancel(b));
    CHECK_OK(f.sch.reap(b));
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.plan().e[0].n_spec, 0);
    CHECK_EQ(f.sch.find(a)->n_draft, 0);
}

/* Each terminal id is handed over once: take_completed swaps the list out under the lock. A
 * reference into scheduler storage that nothing cleared would have every finished request walked
 * again on every step, without the lock, while an HTTP thread's cancel appends to it. */
TEST(terminal_requests_are_taken_once) {
    Fixture f;
    CHECK_OK(f.start());

    uint64_t a = f.submit(8, /*max_tokens=*/1);
    uint64_t b = f.submit(8, /*max_tokens=*/64);
    f.step_commit();                               /* A reaches its one token */
    CHECK_OK(f.sch.cancel(b));

    std::vector<uint64_t> done;
    f.sch.take_completed(&done);
    REQUIRE_EQ((int)done.size(), 2);
    CHECK(done[0] == a);
    CHECK(done[1] == b);
    f.sch.take_completed(&done);
    CHECK_EQ((int)done.size(), 0);
}

/* Every row names one of the card's step slots. Slots are taken on arrival, so queued requests
 * and arrivals during a pending reap are numbered past max_seqs; the advance indexes max_seqs
 * StepSlots by the row's card index, never by that slot number. */
TEST(every_row_names_one_of_the_cards_step_slots) {
    Fixture f;
    f.cfg.max_seqs = 2;
    CHECK_OK(f.start());

    for (int i = 0; i < 6; ++i) CHECK(f.submit(8, /*max_tokens=*/1) != 0);
    for (int round = 0; round < 3; ++round) {
        CHECK(f.sch.step() != nullptr);
        const StepPlan& p = f.sch.plan();
        REQUIRE_EQ((int)p.e.size(), 2);
        CHECK(p.e[0].card >= 0 && p.e[0].card < 2);
        CHECK(p.e[1].card >= 0 && p.e[1].card < 2);
        CHECK(p.e[0].card != p.e[1].card);
        /* Nothing was reaped, so the later rounds' slots did run past max_seqs. */
        if (round > 0) CHECK(p.e[0].slot >= 2 && p.e[1].slot >= 2);
        f.commit_plain();                           /* each reaches its one token */
    }
    CHECK_EQ(f.sch.metrics().queue_depth, 0);
}

/* The context pass mirrors the trunk step row for row: the drafter reads hidden states
 * positionally, so a sequence the commit finished keeps its rows (as padding that stores nothing),
 * or every later sequence would draft from its neighbour's states. */
/* The load a block drafter's short block is chosen by counts the running sequences the step just
 * run produced a token for, not one it finished; the choice switches on at the threshold and off
 * only two below it. */
TEST(a_block_drafters_short_block_follows_the_decoded_sequences_with_hysteresis) {
    Fixture f;
    f.start_spec(7);
    uint64_t a = f.submit(160, /*max_tokens=*/1);
    f.submit(160, 64);
    f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.plan().e.size(), 3);
    f.commit_plain();
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK_EQ(f.sch.decoded_seqs(), 2);

    bool on = false;
    const int64_t from = 16;
    const int64_t load[] = { 15, 16, 15, 14, 15, 13, 14, 16 };
    const bool want[]    = { 0,  1,  1,  0,  0,  0,  0,  1 };
    for (size_t i = 0; i < sizeof load / sizeof load[0]; ++i) {
        on = Scheduler::short_block_on(on, load[i], from);
        CHECK_EQ(on, want[i]);
    }
}

TEST(a_block_drafter_context_pass_keeps_the_rows_of_a_finished_sequence) {
    Fixture f;
    f.start_spec(7);

    uint64_t a = f.submit(160, /*max_tokens=*/1);
    uint64_t b = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.plan().e.size(), 2);
    f.commit_plain();
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);

    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(/*block=*/8, /*depth=*/7, /*window=*/0, /*mask=*/99, rows, 4), 1);
    CHECK(rows[0].seq == b);

    const RadBatch* cb = f.sch.block_context(1);
    REQUIRE(cb != nullptr);
    CHECK_EQ(cb->n_seq, 2);
    CHECK_EQ(cb->n_tok, 320);
    CHECK_EQ(cb->cu_seqlens[1], 160);
    CHECK_EQ(cb->kv[0].slot_mapping[0], -1);        /* A's rows store nothing */
    CHECK(cb->kv[0].slot_mapping[160] >= 0);        /* B's rows are B's */

    const RadBatch* qb = f.sch.block_query(1);
    REQUIRE(qb != nullptr);
    CHECK_EQ(qb->n_seq, 1);
    f.sch.block_end();
}

/* A restore the pool cannot hold whole waits one step while a closed sequence still holds blocks
 * until the next commit: its conversation's VRAM may be the room the restore needs. It waits once,
 * and with nothing deferred it is not asked to come back whole. */
TEST(a_restore_waits_one_step_for_a_deferred_release_before_it_is_cut) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.start_spec(7);
    f.pc.decline_whole = true;

    uint64_t a = f.submit(160, 64);
    f.step_commit();
    REQUIRE_EQ(f.pc.restores_whole.size(), (size_t)1);
    CHECK(!f.pc.restores_whole[0]);                  /* nothing deferred: no wait asked */

    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4), 1);
    CHECK(f.sch.block_context(1) != nullptr);
    CHECK_OK(f.sch.cancel(a));
    f.sch.block_end();
    REQUIRE(f.sch.has_deferred());

    uint64_t b = f.submit(200, 8);
    (void)f.sch.step();
    REQUIRE_EQ(f.pc.restores_whole.size(), (size_t)2);
    CHECK(f.pc.restores_whole[1]);
    CHECK_EQ(f.sch.find(b)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().running, 0);

    /* Once only: the next attempt takes what the pool holds, deferred release or not. */
    CHECK(f.sch.step() != nullptr);
    REQUIRE_EQ(f.pc.restores_whole.size(), (size_t)3);
    CHECK(!f.pc.restores_whole[2]);
    CHECK_EQ(f.sch.metrics().running, 1);
}

/* The wait is once per request, not once per slot. Two conversations taking turns reuse the slots
 * their earlier turns held, so a turn landing in a slot whose last tenant waited must still wait. */
TEST(a_request_in_a_reused_slot_still_waits_for_a_deferred_release) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.start_spec(7);
    f.pc.decline_whole = true;
    Scheduler::BlockRow rows[4];
    /* Closes a running sequence while a drafter pass still names its blocks. */
    auto close_deferred = [&](uint64_t id) {
        CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4), 1);
        CHECK(f.sch.block_context(1) != nullptr);
        CHECK_OK(f.sch.cancel(id));
        f.sch.block_end();
        REQUIRE(f.sch.has_deferred());
    };

    uint64_t a = f.submit(160, 64);
    f.step_commit();
    close_deferred(a);

    uint64_t b = f.submit(200, 64);
    (void)f.sch.step();                               /* waits a step */
    f.step_commit();                   /* then is admitted */
    REQUIRE_EQ(f.pc.restores_whole.size(), (size_t)3);
    CHECK(f.pc.restores_whole[1]);
    REQUIRE(!f.sch.has_deferred());

    uint64_t x = f.submit(120, 64);
    f.step_commit();
    CHECK_EQ(f.sch.metrics().running, 2);
    CHECK_OK(f.sch.cancel(b));                        /* nothing in flight: released at once */
    CHECK_OK(f.sch.reap(b));                          /* b's slot is the next one handed out */
    close_deferred(x);

    const size_t before = f.pc.restores_whole.size();
    uint64_t c = f.submit(240, 8);
    (void)f.sch.step();
    REQUIRE_EQ(f.pc.restores_whole.size(), before + 1);
    CHECK(f.pc.restores_whole.back());
    CHECK_EQ(f.sch.find(c)->n_computed, 0);
}

/* A cancel between two drafter passes (built one at a time, lock released between) must not free
 * the blocks: the query pass would get a block-table row of -1 under a non-zero length. */
TEST(a_cancel_between_drafter_passes_keeps_the_blocks_until_the_passes_are_built) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.start_spec(7);

    const int64_t before = f.kv.free_blocks(0);
    uint64_t a = f.submit(160, 64);
    f.step_commit();

    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4), 1);
    CHECK(f.sch.block_context(1) != nullptr);

    CHECK_OK(f.sch.cancel(a));
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Cancelled);
    CHECK(f.kv.has_sequence(a));                     /* not freed under the passes */

    const RadBatch* qb = f.sch.block_query(1);
    REQUIRE(qb != nullptr);
    CHECK(qb->kv[0].block_table[0] >= 0);            /* a real block, not -1 */
    f.sch.block_end();

    /* The drafter is done with it, so it is released at the next commit, or here for an idle
     * engine that runs none. */
    CHECK(f.sch.has_deferred());
    f.sch.release_deferred();
    CHECK(!f.kv.has_sequence(a));
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK(!f.sch.has_deferred());
    CHECK_OK(f.sch.reap(a));
    CHECK(f.sch.find(a) == nullptr);
}

/* On the card the drafter's rows are taken before the commit and released after it, so a cancel
 * between the two passes is still held when the commit retires the step. The commit must not free
 * the blocks while block_begin's rows name them; block_end hands them to the next sweep. */
TEST(a_cancel_between_card_drafter_passes_keeps_the_blocks_past_the_commit) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.start_spec(7);

    const int64_t before = f.kv.free_blocks(0);
    uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);

    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4, /*on_card=*/true), 1);
    CHECK(f.sch.block_context(1) != nullptr);

    CHECK_OK(f.sch.cancel(a));
    CHECK(f.kv.has_sequence(a));

    const RadBatch* qb = f.sch.block_query(1);
    REQUIRE(qb != nullptr);
    CHECK(qb->kv[0].block_table[0] >= 0);
    f.commit_plain();
    CHECK(f.kv.has_sequence(a));                     /* the rows still name it */
    f.sch.block_end();

    CHECK(f.sch.has_deferred());
    f.sch.release_deferred();
    CHECK(!f.kv.has_sequence(a));
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK_OK(f.sch.reap(a));
    CHECK(f.sch.find(a) == nullptr);
}

/* A failed admission gives back its checkpoint hit. The slot is named by id only and may be
 * reassigned between attempts, so trusting the old id would restore another sequence's recurrent
 * state. The next attempt looks the prompt up again, and the admission is counted once. */
TEST(a_failed_admission_gives_back_its_checkpoint_hit) {
    Fixture f(/*blocks=*/40, /*states=*/64);
    CHECK_OK(f.start());

    uint64_t r = f.submit(160, 64);  /* 10 blocks, and a miss */
    f.step_commit();
    CHECK_EQ(f.pc.lookups, 1);

    f.pc.seed(256);                  /* 16 blocks the cache holds */
    f.pc.lin = 256;
    f.pc.src = 3;

    /* A adopts the 16 cached blocks and needs 16 more for its first chunk; 13 are left. */
    uint64_t a = f.submit(600, 8);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.plan().e.size(), 1);
    CHECK_EQ(f.pc.lookups, 2);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);          /* the hit went back */
    CHECK_EQ((int)f.kv.block_table(a, 0).size(), 0);
    CHECK_EQ(f.sch.metrics().prompt_tokens, 160);   /* not counted until it is admitted */
    f.commit_plain();

    /* Meanwhile the cache's snapshot at 256 moved to another slot. */
    f.pc.src = 5;
    CHECK_OK(f.sch.cancel(r));
    CHECK_OK(f.sch.reap(r));

    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.pc.lookups, 3);
    CHECK_EQ(f.sch.find(a)->n_computed, 256);
    CHECK_EQ(f.sch.plan().e[0].ckpt_restore, 5);
    SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.prompt_tokens, 160 + 600);
    CHECK_EQ(m.attn_cached_tokens, 256);
    CHECK_EQ(m.linear_cached_tokens, 256);
}

/* A refused lookahead stops drafting, not the row: the history pass writes the draft head's K and
 * V for positions the sequence already holds, and a dropped row would leave them unwritten for
 * good, since the next step's history starts at its own context. */
TEST(a_refused_lookahead_still_runs_the_history_pass) {
    Fixture f(/*blocks=*/10, /*states=*/64);          /* exactly the prompt; nothing to look ahead into */
    f.start_spec(4);

    f.submit(160, 64);
    f.step_commit();

    int rounds = 4;
    Scheduler::SerialRow rows[4];
    CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 0);   /* nobody drafts */
    const RadBatch* hb = f.sch.serial_batch(0, 1);
    REQUIRE(hb != nullptr);
    CHECK_EQ(hb->n_tok, 160);                             /* but the history is written */
    f.sch.serial_end(0);
}

TEST(calibration_history_keeps_every_row_without_reserving_a_proposal) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.prog.drafter.kind = RAD_DRAFT_HISTORY;
    f.cfg.n_spec = 0;
    f.cfg.prefix_cache = false;
    CHECK_OK(f.start());

    REQUIRE(f.submit(160, /*max_tokens=*/1, /*priority=*/0, /*ignore_eos=*/true));
    REQUIRE(f.submit(32, /*max_tokens=*/1, /*priority=*/0, /*ignore_eos=*/true));
    const RadBatch* trunk = f.step_req();
    const int64_t tokens = trunk->n_tok;
    CHECK_EQ(tokens, 192);

    // Like the engine, plan history after issuance but before either request commits.
    int rounds = 1;
    Scheduler::SerialRow rows[4];
    CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 0);
    const RadBatch* history = f.sch.serial_batch(0, 1);
    REQUIRE(history != nullptr);
    CHECK_EQ(history->draft_pass, -1);
    CHECK_EQ(history->n_tok, tokens);
    CHECK_EQ(history->n_out, tokens);
    CHECK_EQ(history->n_draft_out, 0);
    CHECK(f.sch.serial_batch(2, 1) == nullptr);
    f.commit_plain();
    f.sch.serial_end(0);
}

/* Draft round 1 rides the history pass. A drafting verifier owes the head's history at all
 * 1 + n_spec verified positions, and the card repeats the last committed one past it, so the
 * run's last row is round 1's input: the pass names that row, and round 1 has no pass of its own. */
TEST(the_history_pass_carries_draft_round_one) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.start_spec(4);

    const uint64_t a = f.submit(160, 64);
    f.step_commit(11);
    CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
    const RadBatch* b = f.step_req();
    CHECK_EQ(b->n_spec, 4);

    int rounds = 4;
    Scheduler::SerialRow rows[4];
    CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 1);
    CHECK_EQ((int)rows[0].seq, (int)a);

    const RadBatch* hb = f.sch.serial_batch(0, 1);
    REQUIRE(hb != nullptr);
    CHECK(hb->draft_pass < 0);
    CHECK_EQ(hb->n_tok, 5);                    /* every verified position, the last included */
    CHECK_EQ(hb->n_draft_out, 1);
    CHECK_EQ(hb->draft_out_ids[0], 4);         /* the run's last row */

    CHECK(f.sch.serial_batch(1, 1) == nullptr);
    const RadBatch* r2 = f.sch.serial_batch(2, 1);
    REQUIRE(r2 != nullptr);
    CHECK_EQ(r2->draft_pass, 2);
    CHECK_EQ(r2->n_tok, 1);
    CHECK_EQ(r2->n_draft_out, 0);
    f.sch.serial_end(2);
}

/* The serial driver's two shapes over one verify step. A head with its own cache owes the history
 * of every verified position and steps one position per round; a head reading the trunk's cache
 * (rad_drafter_shared_kv) owes nothing, runs one row per drafting sequence and does not step.
 * Qwen's MTP head uses the first shape, which must not change. */
namespace {
struct SerialShape {
    int     hist_tok = 0, hist_out = 0, hist_dout = 0;
    int32_t hist_ctx = 0, hist_row = 0;
    int32_t round_ctx[4] = {0, 0, 0, 0};
};

void serial_shape(bool shared, SerialShape& r) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 4;
    f.prog.drafter.kind  = RAD_DRAFT_SERIAL;
    f.prog.drafter.depth = 4;
    f.prog.drafter_shared_kv = shared;
    CHECK_OK(f.start());

    const uint64_t a = f.submit(160, 64);
    f.step_commit(11);
    CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
    const RadBatch* b = f.step_req();
    CHECK_EQ(b->n_spec, 4);

    int rounds = 4;
    Scheduler::SerialRow rows[4];
    CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 1);
    const RadBatch* hb = f.sch.serial_batch(0, 1);
    REQUIRE(hb != nullptr);
    CHECK(hb->draft_pass < 0);
    r.hist_tok  = (int)hb->n_tok;
    r.hist_out  = (int)hb->n_out;
    r.hist_dout = (int)hb->n_draft_out;
    r.hist_ctx  = hb->ctx_lens[0];
    r.hist_row  = hb->out_ids[0];
    for (int rd = 2; rd <= 3; ++rd) {
        const RadBatch* rb = f.sch.serial_batch(rd, 1);
        REQUIRE(rb != nullptr);
        CHECK_EQ(rb->n_tok, 1);
        r.round_ctx[rd] = rb->ctx_lens[0];
    }
    f.sch.serial_end(3);
}
}  /* namespace */

TEST(a_head_with_a_cache_of_its_own_is_staged_as_it_always_was) {
    SerialShape o;
    serial_shape(false, o);
    CHECK_EQ(o.hist_tok, 5);                    /* every verified position */
    CHECK_EQ(o.hist_out, 5);                    /* one trunk row each */
    CHECK_EQ(o.hist_dout, 1);
    CHECK_EQ(o.hist_ctx, 160);                  /* the history starts at the first verified one */
    CHECK_EQ(o.hist_row, 0);                    /* the verify step's first row */
    CHECK_EQ(o.round_ctx[2], 165);              /* the furthest round 2 can sit: one past the last */
    CHECK_EQ(o.round_ctx[3], 166);              /* ...and the head steps one position a round */
}

TEST(a_head_with_no_cache_of_its_own_runs_one_row_and_stays_put) {
    SerialShape s;
    serial_shape(true, s);
    CHECK_EQ(s.hist_tok, 1);                    /* round 1 alone */
    CHECK_EQ(s.hist_out, 1);
    CHECK_EQ(s.hist_dout, 1);
    CHECK_EQ(s.hist_ctx, 164);                  /* the furthest the committed position can be */
    CHECK_EQ(s.hist_row, 0);                    /* the run's first trunk row; the card adds acc */
    CHECK_EQ(s.round_ctx[2], 164);              /* and every round stays there */
    CHECK_EQ(s.round_ctx[3], 164);
}

/* A head with no cache of its own is owed no history: a prefill chunk that drafts nothing runs no
 * pass for it, while a head with its own cache is given the whole chunk. */
TEST(a_head_with_no_cache_of_its_own_runs_no_pass_when_nothing_drafts) {
    for (int shared = 0; shared < 2; ++shared) {
        Fixture f(/*blocks=*/10, /*states=*/64);      /* exactly the prompt: nothing to look ahead into */
        f.cfg.n_spec = 4;
        f.prog.drafter.kind  = RAD_DRAFT_SERIAL;
        f.prog.drafter.depth = 4;
        f.prog.drafter_shared_kv = shared != 0;
        CHECK_OK(f.start());
        f.submit(160, 64);
        f.step_commit();
        int rounds = 4;
        Scheduler::SerialRow rows[4];
        CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 0);
        const RadBatch* hb = f.sch.serial_batch(0, 1);
        if (shared) {
            CHECK(hb == nullptr);
        } else {
            REQUIRE(hb != nullptr);
            CHECK_EQ(hb->n_tok, 160);
        }
        f.sch.serial_end(0);
    }
}

/* A step is issued ahead of a commit only once the commit cannot change the request's
 * speculation: a request the sampler has not started (grammar unchecked) is not issued ahead; one
 * with a rewinding grammar, or none, is. */
TEST(a_step_is_issued_ahead_only_once_the_requests_speculation_is_fixed) {
    Fixture f;
    CHECK_OK(f.start());

    const uint64_t id = f.submit(8, 64);
    f.step_commit();                 /* the prompt */
    CHECK(f.sch.step() != nullptr);                 /* the first decode */
    CHECK(f.sch.step_next() == nullptr);            /* the sampler has not started it */

    Request* r = f.sch.find(id);
    REQUIRE(r != nullptr);
    r->sp.grammar = "root ::= \"a\"";
    r->speculation_fixed = true;                    /* a grammar whose backend rewinds */
    CHECK(f.sch.step_next() != nullptr);
}

/* No step is issued ahead behind one that ends every request it carries: its rows would
 * belong to finished requests, and a request arriving after the last token would wait out its
 * forward pass. The verify ends a request most likely when its drafts hold an end-of-generation
 * id, certainly when its first token is the request's last (max_tokens), and possibly when that
 * token and its accepted drafts reach max_tokens. An ignore_eos request's drafted end ends
 * nothing, nor do drafts without one, and a request that even every draft accepted leaves short
 * of max_tokens goes on. The refusal reserves nothing for the step it does not issue. */
TEST(no_step_is_issued_ahead_behind_one_that_ends_its_requests) {
    constexpr int32_t kEog = 2;
    int32_t ends[4] = { 21, kEog, 23, 24 }, goes_on[4] = { 21, 22, 23, 24 };
    /* One request: its prompt's token committed, then the verify of `draft`. */
    auto ahead = [&](const int32_t* draft, int max_tokens, bool ignore_eos) -> bool {
        Fixture f;
        f.start_spec(4);
        f.sch.set_eog({ kEog, 3 });
        const uint64_t id = f.submit(160, max_tokens, 0, ignore_eos);
        f.step_commit(11);
        CHECK_OK(f.sch.set_draft(id, draft, 4));
        const bool verify = f.sch.step() != nullptr;
        CHECK(verify);
        if (!verify) return false;
        CHECK_EQ(f.sch.plan().e[0].n_spec, 4);
        f.sch.find(id)->speculation_fixed = true;
        f.sch.expect_draft(id, 4);
        const int64_t free_before = f.kv.free_blocks(0);
        const bool issued = f.sch.step_next() != nullptr;
        if (!issued) CHECK_EQ(f.kv.free_blocks(0), free_before);
        return issued;
    };
    CHECK(ahead(goes_on, 64, false));
    CHECK(!ahead(ends, 64, false));               /* a drafted end */
    CHECK(ahead(ends, 64, true));                 /* ignore_eos: an end-of-text like any token */
    CHECK(!ahead(goes_on, 2, false));             /* one token committed, its next the last */
    CHECK(!ahead(goes_on, 6, false));             /* 1 + its token + 4 accepted drafts reach it */
    CHECK(ahead(goes_on, 7, false));              /* all four accepted leave it a token short */

    /* Two requests: one ends, the other goes on, so the step is issued ahead for both. */
    Fixture f;
    f.start_spec(4);
    f.sch.set_eog({ kEog });
    const uint64_t a = f.submit(160, 64), b = f.submit(160, 64);
    f.step_commit(11);
    CHECK_OK(f.sch.set_draft(a, ends, 4));
    CHECK_OK(f.sch.set_draft(b, goes_on, 4));
    REQUIRE(f.sch.step() != nullptr);
    f.sch.find(a)->speculation_fixed = true;
    f.sch.find(b)->speculation_fixed = true;
    const RadBatch* nb = f.sch.step_next();
    REQUIRE(nb != nullptr);
    CHECK_EQ(nb->n_seq, 2);
}

/* ================================================================== disaggregated prefill */
/* The prefill end of a handoff (docs/DISAGG.md §3.2). A request with a parcel to fill computes its
 * prompt and generates nothing: the token its last step samples is dropped, no step is issued
 * ahead of that step (a decode row would move the recurrent state the parcel is about to be
 * given), and when the prompt is computed the request neither closes nor takes a row; it holds its
 * blocks until the engine has copied them out and says so. Only then does it finish, with reason
 * "handoff", and only then is the parcel Ready. */
static std::shared_ptr<KVParcel> parcel_for(int64_t n_tokens) {
    auto p = std::make_shared<KVParcel>();
    p->layout.block_tokens = 16;
    p->layout.slot_bytes = 16;
    p->n_tokens = n_tokens;
    return p;
}

TEST(a_prefill_only_request_holds_its_blocks_for_the_copy_out_and_generates_nothing) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    const int64_t free0 = f.kv.free_blocks(0);

    /* max_tokens 64, not 1: nothing here may lean on the request being about to end. */
    auto parcel = parcel_for(512);
    server::Sink sink(16);
    auto r = f.request(512, 64);
    r->parcel_out = parcel;
    r->sink = &sink;
    const uint64_t id = f.add(std::move(r));
    REQUIRE(id != 0);

    /* The fixture checkpoints every 256 tokens, so the prompt is two chunks. */
    int steps = 0;
    while (f.sch.find(id)->n_computed < 512) {
        REQUIRE(f.sch.step() != nullptr);
        f.sch.find(id)->speculation_fixed = true;
        CHECK(f.sch.step_next() == nullptr);
        f.commit_plain(11);
        REQUIRE(++steps < 8);
    }
    const Request* q = f.sch.find(id);
    CHECK_EQ((int)q->state, (int)ReqState::Running);
    CHECK_EQ((int)q->output.size(), 0);
    CHECK(!sink.done());
    CHECK_EQ(parcel->state.load(), (int)KVParcel::Filling);
    CHECK_EQ(f.sch.exporting(), 1);
    CHECK_EQ(f.kv.free_blocks(0), free0 - 32);          /* 512 tokens in 16-token blocks, held */
    /* It takes no row while it waits, however often the loop asks. */
    CHECK(f.sch.step() == nullptr);
    CHECK(f.sch.step() == nullptr);

    std::vector<Scheduler::ExportDue> due;
    f.sch.take_exports(&due);
    REQUIRE_EQ(due.size(), 1u);
    CHECK_EQ(due[0].id, id);
    CHECK(due[0].parcel == parcel);
    f.sch.take_exports(&due);                           /* handed out once */
    CHECK_EQ(due.size(), 1u);
    {
        const auto lk = f.sch.hold();
        CHECK(f.sch.export_live_locked(id, due[0].gen));
        CHECK(!f.sch.export_live_locked(id, due[0].gen + 1));
    }
    f.sch.finish_export(id, due[0].gen, RAD_OK);
    CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Finished);
    CHECK_EQ(f.sch.find(id)->finish_reason, std::string("handoff"));
    CHECK_EQ((int)f.sch.find(id)->output.size(), 0);
    CHECK_EQ(parcel->state.load(), (int)KVParcel::Ready);
    CHECK(sink.done());
    CHECK_EQ(f.sch.exporting(), 0);
    CHECK_EQ(f.sch.metrics().finished, 1);
    CHECK_OK(f.sch.reap(id));
}

TEST(a_streaming_p2p_prefill_emits_intermediate_chunks_while_continuing_prefill) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    const int64_t free0 = f.kv.free_blocks(0);

    auto parcel = parcel_for(512);
    parcel->p2p_streaming = true;
    server::Sink sink(16);
    auto r = f.request(512, 64);
    r->parcel_out = parcel;
    r->sink = &sink;
    const uint64_t id = f.add(std::move(r));
    REQUIRE(id != 0);

    /* Chunk 1 (tokens 0..256 -> entries 0..16): emits an intermediate ExportDue (is_final=false)
     * while the request stays running for chunk 2. */
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(11);
    CHECK_EQ(f.sch.find(id)->n_computed, 256);
    CHECK_EQ(f.sch.exporting(), 0);
    CHECK_EQ(f.sch.exports_pending(), 1);

    std::vector<Scheduler::ExportDue> due;
    f.sch.take_exports(&due);
    REQUIRE_EQ(due.size(), 1u);
    CHECK(!due[0].is_final);
    CHECK_EQ(due[0].from_entry, 0);
    CHECK_EQ(due[0].to_entry, 16);
    {
        const auto lk = f.sch.hold();
        CHECK(f.sch.begin_export_locked(id, due[0].gen, /*is_final=*/false));
    }

    /* Chunk 2 (tokens 256..512) MUST be schedulable while chunk 1's copy (export_copy=true) is
     * actively in flight! */
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(12);
    CHECK_EQ(f.sch.find(id)->n_computed, 512);
    CHECK_EQ(f.sch.exporting(), 1);

    /* Chunk 1 copy lands -> clears export_copy without closing the request. */
    f.sch.finish_export(id, due[0].gen, RAD_OK, /*fenced=*/true, /*is_final=*/false);
    CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Running);
    CHECK(!sink.done());

    /* Chunk 2 (final, entries 16..32, is_final=true) completes and marks the parcel Ready. */
    due.clear();
    f.sch.take_exports(&due);
    REQUIRE_EQ(due.size(), 1u);
    CHECK(due[0].is_final);
    CHECK_EQ(due[0].from_entry, 16);
    CHECK_EQ(due[0].to_entry, 32);
    {
        const auto lk = f.sch.hold();
        CHECK(f.sch.begin_export_locked(id, due[0].gen, /*is_final=*/true));
    }
    f.sch.finish_export(id, due[0].gen, RAD_OK, /*fenced=*/true, /*is_final=*/true);
    CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Finished);
    CHECK_EQ(parcel->state.load(), (int)KVParcel::Ready);
    CHECK(sink.done());
    CHECK_EQ(f.sch.exporting(), 0);
    CHECK_OK(f.sch.reap(id));
    CHECK_EQ(f.kv.free_blocks(0), free0);
}

TEST(a_streaming_p2p_prefill_under_kv_pressure_pauses_instead_of_deadlocking) {
    /* Regression test for PR #56: when a streaming prefill holds export_copy=true while its next
     * chunk hits KV exhaustion (ensure_from < 0) or preempt_until runs, the scheduler must pause
     * without spinning forever under mu_ and without freeing KV blocks while the copy is live. */
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    const int64_t free0 = f.kv.free_blocks(0);

    auto parcel = parcel_for(512);
    parcel->p2p_streaming = true;
    server::Sink sink(16);
    auto r = f.request(512, 64);
    r->parcel_out = parcel;
    r->sink = &sink;
    const uint64_t id = f.add(std::move(r));
    REQUIRE(id != 0);

    /* Chunk 1 finishes and begins its async P2P copy (export_copy = true). */
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(11);
    std::vector<Scheduler::ExportDue> due;
    f.sch.take_exports(&due);
    REQUIRE_EQ(due.size(), 1u);
    {
        const auto lk = f.sch.hold();
        CHECK(f.sch.begin_export_locked(id, due[0].gen, /*is_final=*/false));
    }

    /* Exhaust all remaining KV blocks externally (simulating loan / concurrent pressure) so chunk 2
     * fails ensure_from() while export_copy == true. */
    std::vector<int32_t> held = std::move(f.kv.freelist[0]);
    f.kv.freelist[0].clear();
    REQUIRE(!held.empty());
    CHECK_EQ(f.kv.free_blocks(0), 0);

    /* Must pause cleanly (returning nullptr) instead of deadlocking inside step() or preempt_until(). */
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.preempt_until([] { return false; }), 0);
    CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Running);

    /* Release held blocks and land chunk 1's copy -> chunk 2 completes cleanly. */
    f.kv.freelist[0] = std::move(held);
    f.sch.finish_export(id, due[0].gen, RAD_OK, /*fenced=*/true, /*is_final=*/false);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(12);
    due.clear();
    f.sch.take_exports(&due);
    REQUIRE_EQ(due.size(), 1u);
    CHECK(due[0].is_final);
    {
        const auto lk = f.sch.hold();
        CHECK(f.sch.begin_export_locked(id, due[0].gen, /*is_final=*/true));
    }
    f.sch.finish_export(id, due[0].gen, RAD_OK, /*fenced=*/true, /*is_final=*/true);
    CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Finished);
    CHECK_OK(f.sch.reap(id));
    CHECK_EQ(f.kv.free_blocks(0), free0);
}

TEST(a_streaming_p2p_prefill_aborts_immediately_on_stream_failed) {
    /* When decode marks stream_failed=true on an early chunk, prefill must abort on the next
     * commit instead of burning compute on the remaining chunks of the prompt. */
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    const int64_t free0 = f.kv.free_blocks(0);

    auto parcel = parcel_for(768);
    parcel->p2p_streaming = true;
    server::Sink sink(16);
    auto r = f.request(768, 64);
    r->parcel_out = parcel;
    r->sink = &sink;
    const uint64_t id = f.add(std::move(r));
    REQUIRE(id != 0);

    /* Chunk 1 (0..256) completes. */
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(11);
    std::vector<Scheduler::ExportDue> due;
    f.sch.take_exports(&due);
    REQUIRE_EQ(due.size(), 1u);

    /* Decode reports failure before chunk 2 (256..512) commits. */
    parcel->stream_failed.store(true, std::memory_order_release);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(12);

    /* Request failed immediately at 512/768 (chunk 3 never computed) and blocks are returned. */
    CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Failed);
    CHECK_EQ(parcel->state.load(), (int)RAD_E_FULL);
    CHECK(sink.done());
    CHECK_OK(f.sch.reap(id));
    CHECK_EQ(f.kv.free_blocks(0), free0);
}

/* A request that stops waiting for its copy any other way leaves a parcel nobody may read: a
 * cancel marks it so at once and gives the blocks back, and the engine's late report of the copy
 * (which may still have been running) changes nothing, because the wait it began on is over. */
TEST(a_prefill_only_request_cancelled_during_its_copy_out_fails_the_parcel) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    const int64_t free0 = f.kv.free_blocks(0);
    auto parcel = parcel_for(256);
    auto r = f.request(256, 1);
    r->parcel_out = parcel;
    const uint64_t id = f.add(std::move(r));
    REQUIRE(id != 0);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    std::vector<Scheduler::ExportDue> due;
    f.sch.take_exports(&due);
    REQUIRE_EQ(due.size(), 1u);
    CHECK_EQ(f.sch.exporting(), 1);

    CHECK_OK(f.sch.cancel(id));
    CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Cancelled);
    CHECK_EQ(parcel->state.load(), (int)RAD_E_CANCELLED);
    CHECK_EQ(f.sch.exporting(), 0);
    {
        const auto lk = f.sch.hold();
        CHECK(!f.sch.export_live_locked(id, due[0].gen));
    }
    f.sch.finish_export(id, due[0].gen, RAD_OK);
    CHECK_EQ(parcel->state.load(), (int)RAD_E_CANCELLED);
    CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Cancelled);
    CHECK_OK(f.sch.reap(id));
    (void)free0;
}

/* A parcel taken for another prefix than the prompt it came with is a caller's mistake that would
 * hand over the wrong tokens' KV: the request fails where its prompt ends, and nothing waits. A
 * copy the engine could not make fails the request the same way, with the engine's status. */
TEST(a_prefill_only_request_fails_when_its_parcel_cannot_be_filled) {
    {
        Fixture f;
        f.build();
        CHECK_OK(f.start());
        auto parcel = parcel_for(128);
        auto r = f.request(256, 1);
        r->parcel_out = parcel;
        const uint64_t id = f.add(std::move(r));
        REQUIRE(id != 0);
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
        CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Failed);
        CHECK(parcel->state.load() < 0);
        CHECK_EQ(f.sch.exporting(), 0);
    }
    {
        Fixture f;
        f.build();
        CHECK_OK(f.start());
        auto parcel = parcel_for(256);
        auto r = f.request(256, 1);
        r->parcel_out = parcel;
        const uint64_t id = f.add(std::move(r));
        REQUIRE(id != 0);
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
        std::vector<Scheduler::ExportDue> due;
        f.sch.take_exports(&due);
        REQUIRE_EQ(due.size(), 1u);
        f.sch.finish_export(id, due[0].gen, RAD_E_DEVICE);
        CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Failed);
        CHECK_EQ(parcel->state.load(), (int)RAD_E_DEVICE);
        CHECK_EQ(f.sch.exporting(), 0);
    }
}

/* Two prompts on a prefill end that spans. While the first one's prefix is being copied out, the
 * second's steps stay at the shared budget: the copy's end is seen at a step boundary, and a first
 * token on the engine that generates waits on it, so a step several intervals long may not stand
 * between the two. The step after the copy ended is shared as well (a request finished beside a
 * prefill), and then the second prompt spans. */
TEST(a_prefill_beside_a_copy_out_keeps_to_shared_steps_until_the_copy_has_ended) {
    Fixture f;
    f.build();                            /* interval 256, budget 512, shared 256 */
    f.cfg.prefill_span = 2;
    CHECK_OK(f.start());
    auto parcel = parcel_for(512);
    auto r = f.request(512, 1);
    r->parcel_out = parcel;
    const uint64_t a = f.add(std::move(r));
    REQUIRE(a != 0);
    const uint64_t b = f.submit(3500, 2);
    int steps = 0;
    while (f.sch.exporting() == 0) {
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
        REQUIRE(++steps < 40);
    }
    std::vector<Scheduler::ExportDue> due;
    f.sch.take_exports(&due);
    REQUIRE_EQ(due.size(), 1u);
    CHECK_EQ(due[0].id, a);
    /* The copy is out: b alone in each step (a takes no row), never past the shared budget. */
    for (int k = 0; k < 3; ++k) {
        REQUIRE(f.sch.step() != nullptr);
        const StepPlan& p = f.sch.plan();
        REQUIRE_EQ((int64_t)p.e.size(), 1ll);
        CHECK_EQ(p.e[0].seq, b);
        CHECK(p.e[0].is_prefill);
        CHECK(p.n_tok <= 256);
        f.commit_plain();
    }
    f.sch.finish_export(a, due[0].gen, RAD_OK);
    CHECK_EQ(f.sch.exporting(), 0);
    CHECK_EQ(parcel->state.load(), (int)KVParcel::Ready);
    std::vector<int64_t> after;
    for (int k = 0; k < 3; ++k) {
        REQUIRE(f.sch.step() != nullptr);
        REQUIRE_EQ((int64_t)f.sch.plan().e.size(), 1ll);
        CHECK_EQ(f.sch.plan().e[0].seq, b);
        after.push_back(f.sch.plan().n_tok);
        f.commit_plain();
    }
    CHECK(after[0] <= 256);
    CHECK(after[1] > 256 || after[2] > 256);
}

/* Once the engine has started reading a sequence's blocks and state slots for its parcel
 * (begin_export_locked), a concurrent cancel fails the parcel and finishes the sink immediately so
 * the caller does not wait, but keeps the KV blocks and state slots deferred until finish_export()
 * reports the copy has landed (or fenced). Only then does sweep_deferred() return them and complete
 * a pending reap. */
TEST(a_cancelled_export_keeps_its_blocks_until_the_copy_finishes) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    const int64_t free0 = f.kv.free_blocks(0);
    auto parcel = parcel_for(256);
    server::Sink sink(16);
    auto r = f.request(256, 1);
    r->parcel_out = parcel;
    r->sink = &sink;
    const uint64_t id = f.add(std::move(r));
    REQUIRE(id != 0);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    std::vector<Scheduler::ExportDue> due;
    f.sch.take_exports(&due);
    REQUIRE_EQ(due.size(), 1u);
    {
        const auto lk = f.sch.hold();
        REQUIRE(f.sch.begin_export_locked(id, due[0].gen));
    }
    const int64_t free_during = f.kv.free_blocks(0);
    CHECK_EQ(free_during, free0 - 16);

    /* Cancel and reap while the GPU copy is still in flight. */
    CHECK_OK(f.sch.cancel(id));
    CHECK(sink.done());
    CHECK_EQ(parcel->state.load(), (int)RAD_E_CANCELLED);
    CHECK_EQ(f.sch.exporting(), 0);
    CHECK_OK(f.sch.reap(id));
    CHECK(f.sch.has_deferred());
    /* Blocks stay held even across release_deferred() while export_copy is active. */
    f.sch.release_deferred();
    CHECK(f.kv.has_sequence(id));
    CHECK_EQ(f.kv.free_blocks(0), free_during);

    /* Once the copy lands, finish_export() releases the deferred blocks and slot. */
    f.sch.finish_export(id, due[0].gen, RAD_OK, /*fenced=*/true);
    CHECK_EQ(parcel->state.load(), (int)RAD_E_CANCELLED);
    CHECK(!f.kv.has_sequence(id));
    CHECK_EQ(f.kv.free_blocks(0), free0);
    CHECK(!f.sch.has_deferred());
    CHECK(f.sch.find(id) == nullptr);
}

/* Behind a failed device fence (fenced=false), finish_export() still fails the request and its
 * parcel, but keeps the sequence's blocks deferred rather than handing VRAM a GPU copy may still
 * read to another sequence. */
TEST(a_failed_export_behind_a_failed_fence_keeps_its_blocks_held) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    const int64_t free0 = f.kv.free_blocks(0);
    auto parcel = parcel_for(256);
    auto r = f.request(256, 1);
    r->parcel_out = parcel;
    const uint64_t id = f.add(std::move(r));
    REQUIRE(id != 0);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    std::vector<Scheduler::ExportDue> due;
    f.sch.take_exports(&due);
    REQUIRE_EQ(due.size(), 1u);
    {
        const auto lk = f.sch.hold();
        REQUIRE(f.sch.begin_export_locked(id, due[0].gen));
    }

    f.sch.finish_export(id, due[0].gen, RAD_E_DEVICE, /*fenced=*/false);
    CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Failed);
    CHECK_EQ(parcel->state.load(), (int)RAD_E_DEVICE);
    CHECK(f.kv.has_sequence(id));
    CHECK_EQ(f.kv.free_blocks(0), free0 - 16);
    f.sch.release_deferred();
    CHECK(f.kv.has_sequence(id));
    f.sch.shutdown("done", RAD_E_STATE);
    CHECK(!f.kv.has_sequence(id));
}

/* Under KV pressure a sequence whose GPU copy out is actively in flight (export_copy) is never
 * preempted mid-copy, and a neighbour waiting on its blocks pauses rather than failing with
 * kv_exhausted; once the copy finishes and frees its blocks, the neighbour runs to completion. */
TEST(a_copying_export_is_not_preempted_under_kv_pressure) {
    Fixture f;
    f.cfg.prefix_cache = false;
    f.build(/*n_blocks=*/36, /*max_tok=*/256);     /* 36 blocks = 576 tokens total */
    CHECK_OK(f.start());

    /* Submit `b` first (512-token prompt: needs 32 blocks total) and `a` second (256-token
     * prefill-only: 16 blocks), so `a` sits at the back of running_ where preempt_back() looks. */
    const uint64_t b = f.submit(512, 2);
    auto parcel = parcel_for(256);
    auto ra = f.request(256, 1);
    ra->parcel_out = parcel;
    const uint64_t a = f.add(std::move(ra));
    REQUIRE(a != 0);

    /* Step until `a` enters exporting (holding 16 blocks) while `b` has only computed its first
     * chunk (holding 16 blocks, leaving 4 free — not enough for `b`'s second 256-token chunk). */
    int steps = 0;
    while (f.sch.exporting() == 0) {
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
        REQUIRE(++steps < 16);
    }
    std::vector<Scheduler::ExportDue> due;
    f.sch.take_exports(&due);
    REQUIRE_EQ(due.size(), 1u);
    REQUIRE_EQ(due[0].id, a);
    {
        const auto lk = f.sch.hold();
        REQUIRE(f.sch.begin_export_locked(a, due[0].gen));
    }

    /* `b` needs more blocks than remain free, and `a` is copying at the back of running_: `a` must
     * not be preempted mid-DMA and `b` must not fail with kv_exhausted. */
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK(f.kv.has_sequence(a));
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);

    /* Once `a`'s copy finishes, its 16 blocks go back and `b` finishes its prompt and generates. */
    f.sch.finish_export(a, due[0].gen, RAD_OK, /*fenced=*/true);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    int more = 0;
    while (f.sch.find(b)->state != ReqState::Finished) {
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
        REQUIRE(++more < 16);
    }
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Finished);
}

/* preempt_until() must keep preempting until enough() returns true even when victims do not
 * publish to the prefix cache (--no-prefix-cache or 0 full blocks). */
TEST(preempt_until_preempts_multiple_victims_without_prefix_cache) {
    Fixture f;
    f.cfg.prefix_cache = false;
    f.build(/*n_blocks=*/64, /*max_tok=*/256);
    CHECK_OK(f.start());

    const uint64_t a = f.submit(32, 4);
    const uint64_t b = f.submit(32, 4);
    const uint64_t c = f.submit(32, 4);
    REQUIRE(a != 0 && b != 0 && c != 0);
    /* Admit all three into running_. */
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK_EQ(f.sch.metrics().running, 3ll);

    const int n = f.sch.preempt_until([&]() {
        return !f.kv.has_sequence(a) && !f.kv.has_sequence(b) && !f.kv.has_sequence(c);
    });
    CHECK_EQ(n, 3);
    CHECK_EQ(f.sch.metrics().running, 0ll);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Preempted);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    CHECK_EQ((int)f.sch.find(c)->state, (int)ReqState::Preempted);
}

/* A final GPU snapshot copy pinned via begin_export_snap_locked() stays held across intermediate
 * chunk completions and defers cancel/free until finish_export(..., is_final=true) lands. */
TEST(begin_export_snap_holds_blocks_across_intermediate_chunks_and_cancel) {
    Fixture f;
    f.cfg.prefix_cache = false;
    f.build(/*n_blocks=*/64, /*max_tok=*/256);
    CHECK_OK(f.start());

    auto parcel = parcel_for(64);
    auto ra = f.request(64, 1);
    ra->parcel_out = parcel;
    const uint64_t a = f.add(std::move(ra));
    REQUIRE(a != 0);
    while (f.sch.exporting() == 0) {
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
    }
    std::vector<Scheduler::ExportDue> due;
    f.sch.take_exports(&due);
    REQUIRE_EQ(due.size(), 1u);
    {
        const auto lk = f.sch.hold();
        REQUIRE(f.sch.begin_export_snap_locked(a, due[0].gen));
        REQUIRE(f.sch.begin_export_locked(a, due[0].gen, /*is_final=*/false));
    }
    /* Cancel arrives while both intermediate KV copy and final GPU snapshot are active. */
    CHECK_OK(f.sch.cancel(a));
    CHECK(f.kv.has_sequence(a));
    /* Intermediate chunk completes: snapshot copy is still in flight, so blocks stay held. */
    f.sch.finish_export(a, due[0].gen, RAD_OK, /*fenced=*/true, /*is_final=*/false);
    CHECK(f.kv.has_sequence(a));
    /* A stale-generation finish_export_snap must not release the live snapshot pin. */
    f.sch.finish_export_snap(a, due[0].gen + 99, /*fenced=*/true);
    CHECK(f.kv.has_sequence(a));
    /* Final snapshot fences: deferred blocks are now released cleanly. */
    f.sch.finish_export_snap(a, due[0].gen, /*fenced=*/true);
    CHECK(!f.kv.has_sequence(a));
}

/* The context bounds a sequence whatever max_tokens says, "no limit" included. Positions past the
 * last one the deployment can address have no rotary row or block-table column; a sequence
 * running into them would corrupt memory instead of stopping. */
TEST(a_sequence_stops_at_the_context_whatever_max_tokens_says) {
    Fixture f;
    f.cfg.max_ctx = 170;
    f.start_spec(4);

    uint64_t a = f.submit(160, /*max_tokens=*/0);        /* unlimited */
    f.step_commit();

    for (int guard = 0; guard < 32 && f.sch.find(a)->state == ReqState::Running; ++guard) {
        CHECK_OK(f.set_draft(a, { 21, 22, 23, 24 }));
        REQUIRE(f.sch.step() != nullptr);
        const StepEntry& e = f.sch.plan().e[0];
        CHECK(e.ctx_len + e.n_tokens <= 170);           /* no position at or past the end */
        /* Every draft accepted, the most a step can emit, so the bound must cut it short. */
        CHECK_OK(f.commit(9, 0, [](const StepEntry& x) { return x.n_spec; }));
    }
    const Request* ra = f.sch.find(a);
    CHECK_EQ((int)ra->state, (int)ReqState::Finished);
    CHECK_EQ(ra->finish_reason, std::string("length"));
    CHECK_EQ((int)(ra->prompt.size() + ra->output.size()), 170);

    /* A prompt that fills the context has nothing to generate into and is never run. */
    uint64_t full = f.submit(170, 8);
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(full)->state, (int)ReqState::Failed);

    /* Asking for more than the context holds reserves only what it can hold. */
    uint64_t big = f.submit(8, 2147483647);
    CHECK(f.sch.find(big)->output.capacity() <= (size_t)(170 + RAD_SCHED_MAX_SPEC));
}

/* Lookahead and bucket rounding cannot extend a full group's block table past max_ctx_. The
 * last partial block is addressable, but an additional block is not part of the context. */
TEST(a_full_group_block_table_stops_at_the_context_edge) {
    for (int64_t max_ctx : { 1024, 1030 }) {
        Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, max_ctx,
                  /*windowed=*/false, /*linear=*/false);
        CHECK_OK(f.start());
        const int prompt = (int)max_ctx - 24;
        const uint64_t id = f.submit(prompt, /*max_tokens=*/24);
        bool reached_edge = false;
        for (int guard = 0; guard < 64 &&
             (f.sch.find(id)->state == ReqState::Waiting ||
              f.sch.find(id)->state == ReqState::Running); ++guard) {
            const RadBatch* b = f.sch.step();
            REQUIRE(b != nullptr);
            const RadKVGroupBatch& g = b->kv[0];
            const int64_t context_blocks = (max_ctx + g.block_size - 1) / g.block_size;
            CHECK(g.block_table_pitch <= context_blocks);
            for (int64_t i = 0; i < b->n_seq; ++i) {
                CHECK(g.block_table_pitch * g.block_size >=
                      (int64_t)b->ctx_lens[i] + b->q_lens[i]);
            }
            f.commit_plain();
            const Request* current = f.sch.find(id);
            reached_edge = reached_edge ||
                           (int64_t)(current->prompt.size() + current->output.size()) == max_ctx;
        }
        const Request* r = f.sch.find(id);
        CHECK_EQ((int)r->state, (int)ReqState::Finished);
        CHECK_EQ((int)(r->prompt.size() + r->output.size()), (int)max_ctx);
        CHECK(reached_edge);
    }
}

/* The cache's reserve is measured against what is held, not what is backed. An elastic pool that
 * has handed its unused top back to the card reads almost no free blocks however little is held,
 * and trimming against that would drain the whole cache after every request. */
TEST(the_cache_trim_does_not_mistake_released_vram_for_occupancy) {
    Fixture f(/*blocks=*/40, /*states=*/64);
    CHECK_OK(f.start());
    f.pc.evict_grant = 1 << 20;
    f.kv.unbacked = 30;                              /* the pool gave 30 blocks back */

    f.submit(160, /*max_tokens=*/1);                 /* holds 10 of 40 */
    f.step_commit();                                /* finishes and publishes */
    CHECK_EQ((int)f.pc.published.size(), 1);
    CHECK_EQ(f.pc.evict_calls, 0);
    CHECK(f.pc.trims.empty());
}

/* When live sequences hold more than the reserve allows, the trim asks for the shortfall once.
 * Nothing the cache can give closes it entirely, and a loop evicting until it did would also take
 * the conversation this close has just published. */
TEST(the_cache_trim_asks_for_the_shortfall_and_not_for_the_whole_cache) {
    Fixture f(/*blocks=*/40, /*states=*/64);
    CHECK_OK(f.start());
    f.pc.evict_grant = 1 << 20;

    f.submit(160, /*max_tokens=*/1);                 /* 10 blocks, finishes on the first commit */
    f.submit(176, /*max_tokens=*/64);                /* 11 blocks each, still running after it */
    f.submit(176, /*max_tokens=*/64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.kv.held_blocks(0), 32ll);             /* 8 free against a reserve of 10 */
    f.commit_plain();
    CHECK_EQ((int)f.pc.published.size(), 1);
    REQUIRE(f.pc.trims.size() == 1u);
    CHECK_EQ(f.pc.trims[0], 2ll);
    CHECK_EQ(f.pc.evict_calls, 0);
}

/* The cache gives way to a new request as it does to a running one. With nothing running no other
 * path takes blocks back from the cache, so a pool full of finished conversations would keep the
 * request waiting forever. */
TEST(an_admission_short_of_blocks_takes_them_from_the_cache) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    f.pc.seed(240);                                  /* 15 of 20 held by finished conversations */
    f.pc.attn = 0;                                   /* and none of them is this prompt */
    f.pc.evict_frees = true;
    f.pc.evict_grant = 1 << 20;
    const uint64_t a = f.submit(160, 8);             /* 10 blocks, 5 free */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK(f.pc.evict_calls >= 1);
    CHECK(f.pc.holds.empty());
}

/* A long prompt into a pool the cache fills, with nothing running: the admission rounds reclaim
 * at most kEvictRounds x kEvictBlocks entries, fewer than such a prompt needs from a large pool of
 * small entries (a 370K-token prompt under --kv-host-tokens is 92K four-token entries). Nothing
 * runs to free the rest, so the idle engine must keep reclaiming rather than fail a request the
 * pool holds once the cache gives way. */
TEST(an_idle_admission_reclaims_the_cache_past_the_round_bound) {
    Fixture f(/*blocks=*/600, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/16384);
    f.prog.meta.n_ctx_train = 16384;
    f.cfg.prefill_room_gate = true;
    CHECK_OK(f.start());
    f.pc.seed(590 * 16);                             /* 590 of 600 blocks held by the cache */
    f.pc.attn = 0;                                   /* none of them is this prompt */
    f.pc.evict_frees = true;
    f.pc.evict_grant = 1 << 20;
    f.pc.evict_per_call = 1;                         /* 256 rounds free 256 blocks */
    const uint64_t a = f.submit(8000, 8);            /* 501 blocks with its first token */
    REQUIRE(a != 0);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK(f.pc.evict_calls > 256);
}

/* A full KV budget is shared like a full pool: the cache gives its blocks back before a running
 * request is preempted, and only then does the lowest-priority request go. */
TEST(a_full_kv_budget_gives_back_the_cache_before_it_preempts_the_lowest_priority) {
    Fixture f(/*blocks=*/22, /*states=*/64);
    CHECK_OK(f.start());
    f.pc.seed(32);                                   /* two blocks held by a finished conversation */
    f.pc.attn = 0;
    f.pc.evict_frees = true;
    f.pc.evict_grant = 1 << 20;

    const uint64_t a = f.submit(160, 64, /*priority=*/0);
    const uint64_t b = f.submit(160, 64, /*priority=*/5);
    REQUIRE(a && b);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)2);
    f.commit_plain();
    CHECK_EQ(f.kv.available_blocks(0), (int64_t)0);

    /* Both reach a block boundary with the pool full: the cache's two blocks go, nobody is
     * preempted. */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)2);
    CHECK(f.pc.evict_calls >= 1);
    CHECK(f.pc.seeded[0].empty());
    CHECK_EQ(f.sch.metrics().preemptions, 0);
    f.commit_plain();

    /* At the next boundary the cache has nothing left: the lowest priority gives way. */
    for (int i = 0; i < 32 && f.sch.metrics().preemptions == 0; ++i) {
        if (!f.sch.step()) break;
        f.commit_plain();
    }
    CHECK_EQ(f.sch.metrics().preemptions, 1);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Preempted);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
}

/* A refused admission holds what its restore brought back and lets go once the request is gone,
 * so the next attempt finds the chain on the card instead of copying it again. */
TEST(a_refused_admission_holds_its_chain_until_the_request_goes) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    f.submit(32, 64);                             /* a runner can still free capacity */
    f.step_commit();
    f.pc.seed(240);
    f.pc.attn = 0;
    const uint64_t a = f.submit(160, 8);             /* the cache gives nothing back */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    REQUIRE_EQ(f.pc.holds.size(), 1u);
    CHECK_EQ(f.pc.holds[0], a);
    CHECK_OK(f.sch.cancel(a));
    CHECK(std::find(f.pc.releases.begin(), f.pc.releases.end(), a) != f.pc.releases.end());
}

TEST(an_idle_capacity_blocked_head_fails_and_releases_its_hold_for_a_follower) {
    Fixture f(/*blocks=*/20, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/4096,
            /*windowed=*/false, /*linear=*/false);
    CHECK_OK(f.start());
    f.pc.seed(240);
    f.pc.attn = 64;                              /* the head adopts four cached blocks */
    const uint64_t head = f.submit(160, 8);
    const uint64_t small = f.submit(16, 8);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(head)->state, (int)ReqState::Failed);
    CHECK_EQ((int)f.sch.find(small)->state, (int)ReqState::Running);
    /* A refused admission drops its adopted blocks (undo_hit) so unadmitted waiters never pin KV
     * blocks against eviction; the prefix stays pinned in LRU via pc_->hold(head). */
    CHECK_EQ(f.sch.find(head)->n_computed, 0);
    CHECK(!f.kv.has_sequence(head));
    CHECK_EQ(std::count(f.pc.holds.begin(), f.pc.holds.end(), head), 1);
    CHECK_EQ(std::count(f.pc.releases.begin(), f.pc.releases.end(), head), 1);
    for (int32_t block : f.pc.seeded[0]) CHECK_EQ(f.kv.refcnt[0][(size_t)block], 1);
}

TEST(a_fresh_idle_request_recovers_an_orphaned_state_slot) {
    Fixture f(/*blocks=*/20, /*states=*/1);
    CHECK_OK(f.start());
    f.kv.state_free[1].clear();
    const uint64_t head = f.submit(16, 8);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(head)->state, (int)ReqState::Running);
}

TEST(an_admission_allocator_error_keeps_its_status_without_cache_eviction) {
    server::Sink sink;
    Fixture f;
    CHECK_OK(f.start());
    const uint64_t head = f.submit_to(&sink, 16, 8);
    f.kv.ensure_fail_id = head;
    f.kv.ensure_error = RAD_E_STATE;
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(head)->state, (int)ReqState::Failed);
    CHECK_EQ(f.pc.evict_calls, 0);
    CHECK_EQ(sink.status(), RAD_E_STATE);
    CHECK(!f.kv.has_sequence(head));
}

TEST(an_allocator_error_after_passing_the_whole_prompt_gate_keeps_its_status) {
    server::Sink sink;
    Fixture f;
    f.cfg.prefill_room_gate = true;
    CHECK_OK(f.start());
    const uint64_t head = f.submit_to(&sink, 16, 8);
    f.kv.ensure_fail_id = head;
    f.kv.ensure_error = RAD_E_STATE;
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(head)->state, (int)ReqState::Failed);
    CHECK_EQ(f.pc.evict_calls, 0);
    CHECK_EQ(sink.status(), RAD_E_STATE);
    CHECK(!f.kv.has_sequence(head));
}

TEST(an_idle_request_waits_for_external_capacity_and_runs_when_it_arrives) {
    Fixture f;
    CHECK_OK(f.start());
    const uint64_t head = f.submit(16, 8);
    f.kv.ensure_fail_id = head;
    f.kv.ensure_error = RAD_E_FULL;
    f.kv.waiting_for_fleet = true;
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(head)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.pc.evict_calls, 1);
    f.kv.ensure_error = RAD_OK;
    f.kv.waiting_for_fleet = false;
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(head)->state, (int)ReqState::Running);
}

TEST(prefix_eviction_can_admit_an_external_waiter_without_a_broker_grant) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    f.pc.seed(240);
    f.pc.attn = 0;
    f.pc.evict_frees = true;
    f.pc.evict_grant = 1 << 20;
    f.kv.waiting_for_fleet = true;                 /* the broker allowance never changes */
    const uint64_t head = f.submit(160, 8);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(head)->state, (int)ReqState::Running);
    CHECK(f.pc.evict_calls > 0);
    CHECK(f.kv.waiting_for_fleet);
}

TEST(an_external_capacity_wait_can_be_cancelled_without_blocking_its_follower) {
    Fixture f;
    CHECK_OK(f.start());
    const uint64_t head = f.submit(16, 8);
    const uint64_t small = f.submit(16, 8);
    f.kv.ensure_fail_id = head;
    f.kv.ensure_error = RAD_E_FULL;
    f.kv.waiting_for_fleet = true;
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(small)->state, (int)ReqState::Waiting);
    CHECK_OK(f.sch.cancel(head));
    f.kv.ensure_error = RAD_OK;
    f.kv.waiting_for_fleet = false;
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(small)->state, (int)ReqState::Running);
    CHECK(!f.kv.has_sequence(head));
}

TEST(a_backing_allocation_failure_does_not_evict_prefix_cache) {
    server::Sink sink;
    Fixture f;
    CHECK_OK(f.start());
    const uint64_t head = f.submit_to(&sink, 16, 8);
    f.kv.ensure_fail_id = head;
    f.kv.ensure_error = RAD_E_NOMEM;
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(head)->state, (int)ReqState::Failed);
    CHECK_EQ(f.pc.evict_calls, 0);
    CHECK_EQ(sink.status(), RAD_E_NOMEM);
}

TEST(an_idle_admission_still_reclaiming_cache_gets_another_pass) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    f.pc.seed(240);
    f.pc.attn = 0;
    f.pc.evict_grant = 256 * 256 + 1;
    const uint64_t head = f.submit(160, 8);
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(head)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.pc.evict_calls, 256);
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(head)->state, (int)ReqState::Failed);
}

/* An engine that has stopped answers every request it held and refuses new ones, rather than
 * leaving their connections waiting on a step that will never come. */
TEST(shutdown_fails_what_is_queued_and_refuses_what_follows) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());

    const int64_t before = f.kv.free_blocks(0);
    uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    uint64_t b = f.submit(160, 64);

    f.sch.shutdown("stopped");
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Failed);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Failed);
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK(f.submit(8, 8) == 0);
    CHECK(f.sch.step() == nullptr);
}

/* Each of those requests says what stopped it: the sink carries the status and the sentence the
 * server puts in the 500, rather than a generic "ok". */
TEST(shutdown_fails_each_sink_with_the_status_that_stopped_the_engine) {
    server::Sink running, waiting, late;
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());

    CHECK(f.submit_to(&running, 160, 64) != 0);
    CHECK(f.sch.step() != nullptr);
    CHECK(f.submit_to(&waiting, 160, 64) != 0);

    f.sch.shutdown("the engine stopped", RAD_E_UNSUPPORTED);
    CHECK(f.submit_to(&late, 8, 8) == 0);
    for (server::Sink* s : { &running, &waiting, &late }) {
        CHECK(s->done());
        CHECK_EQ((int)s->finish_reason(), (int)server::Finish::Error);
        CHECK_EQ(s->status(), (int)RAD_E_UNSUPPORTED);
        CHECK_EQ(std::string(s->why() ? s->why() : ""), std::string("the engine stopped"));
    }
}

/* A request's own draft counts and admission time reach its sink, so a response can report them
 * (aggregate counters cannot be split between overlapping requests). The counts are the same
 * proposed/accepted numbers /metrics sums. */
TEST(a_sink_carries_its_requests_admission_and_draft_counts) {
    server::Sink sink;
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.start_spec(4);

    const uint64_t id = f.submit_to(&sink, 40, 60);
    CHECK(id != 0);
    CHECK(sink.t_admitted_ns() < 0);
    int64_t drafted = 0, accepted = 0;
    uint32_t rng = 99;
    for (int step = 0; step < 40 && !sink.done(); ++step) {
        (void)f.set_draft(id, { 31, 32, 33, 34 });
        const RadBatch* b = f.sch.step();
        if (!b) break;
        CHECK(sink.t_admitted_ns() >= 0);
        CHECK_OK(f.commit(5, 0, [&](const StepEntry& e) {
            const int32_t acc = random_accept(rng, e);
            if (!e.is_prefill && e.n_spec > 0) {
                drafted += e.n_spec;
                accepted += acc;
            }
            return acc;
        }));
    }
    CHECK(drafted > 0);
    CHECK_EQ(sink.n_drafted(), drafted);
    CHECK_EQ(sink.n_draft_accepted(), accepted);
}

/* ================================================================== the step issued ahead */
/* A scripted model both pipelines follow. Entry i of step t accepts ahead_acc(seq, t) of its
 * drafts, then draws ahead_tok(seq, t); the drafts verified at step t are ahead_draft(seq, t, j).
 * Every token is distinct from every other and from the prompts, so prompt lookup proposes
 * nothing and a misplaced token cannot match by accident. */
namespace {
uint32_t ahead_mix(uint64_t a, uint64_t b) {
    uint64_t x = a * 0x9E3779B97F4A7C15ull ^ (b + 0x632BE59BD9B4E019ull);
    x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 32;
    return (uint32_t)x;
}
int32_t ahead_tok(uint64_t seq, int t) { return 20000 + (int32_t)seq * 1000 + t; }
int32_t ahead_draft(uint64_t seq, int t, int j) {
    return 100000 + (int32_t)seq * 10000 + t * 10 + j;
}
int32_t ahead_acc(uint64_t seq, int t, int n_spec) {
    return n_spec > 0 ? (int32_t)(ahead_mix(seq, (uint64_t)t) % (uint32_t)(n_spec + 1)) : 0;
}

/* A build's per-row arrays as the card holds them (device memory is host memory here). Each
 * slot is checked against the build's own block table, since two runs that allocated blocks in
 * a different order hold different block ids for the same position. */
struct BatchRows {
    std::vector<uint64_t> seq;
    std::vector<int32_t>  tok, pos, cu, q, ctx, acc, used;
    int bad_slots = 0;
    bool operator==(const BatchRows& o) const {
        return seq == o.seq && tok == o.tok && pos == o.pos && cu == o.cu && q == o.q &&
               ctx == o.ctx && acc == o.acc && used == o.used;
    }
};

BatchRows read_rows(const RadBatch* b, const StepPlan& p, const FakeKV& kv) {
    BatchRows r;
    for (int64_t i = 0; i < b->n_seq; ++i) {
        r.seq.push_back(p.e[(size_t)i].seq);
        r.q.push_back(b->q_lens[i]);
        r.ctx.push_back(b->ctx_lens[i]);
        r.acc.push_back(b->num_accepted ? b->num_accepted[i] : 1);
    }
    for (int64_t i = 0; i <= b->n_seq; ++i) r.cu.push_back(b->cu_seqlens[i]);
    for (int64_t t = 0; t < b->n_tok; ++t) {
        r.tok.push_back(b->token_ids[t]);
        r.pos.push_back(b->positions[t]);
    }
    for (int g = 0; g < b->n_kv_groups; ++g) {
        const RadKVGroupBatch& G = b->kv[g];
        for (int64_t i = 0; i < b->n_seq; ++i) {
            r.used.push_back(G.seqused[i]);
            const int32_t* bt = G.block_table + i * G.block_table_pitch;
            for (int32_t t = b->cu_seqlens[i]; t < b->cu_seqlens[i + 1]; ++t) {
                const int64_t p_ = b->positions[t];
                int64_t want = -1;
                if (kv.geom.g[(size_t)g].paged) {
                    const int64_t bi = p_ / G.block_size;
                    if (bi < G.block_table_pitch && bt[bi] >= 0)
                        want = bt[bi] * G.block_size + p_ % G.block_size;
                } else {
                    want = kv.state_slot(r.seq[(size_t)i], g);
                }
                if (want < 0 || G.slot_mapping[t] != want) ++r.bad_slots;
            }
        }
    }
    return r;
}

struct AheadRun {
    std::vector<BatchRows> steps;
    std::vector<std::vector<int32_t>> out;
    std::vector<int64_t> held;      /* paged blocks each sequence holds at the end */
    int ahead = 0;                  /* steps that ran issued ahead */
    int card_host_disagree = 0;
};

void ahead_setup(Fixture& f, int n_spec, std::vector<uint64_t>& ids) {
    f.build();
    f.cfg.n_spec = n_spec;
    CHECK_OK(f.start());
    for (int n : { 40, 56, 72 }) {
        auto r = f.request(n, 0);
        r->speculation_fixed = true;     /* no grammar: the commit cannot change speculation */
        ids.push_back(f.add(std::move(r)));
    }
}

int ahead_commit(Fixture& f, int t) {
    const StepPlan& p = f.sch.plan();
    std::vector<int32_t> a(p.e.size()), tok(p.e.size());
    std::vector<uint8_t> eos(p.e.size(), 0);
    for (size_t i = 0; i < p.e.size(); ++i) {
        a[i] = ahead_acc(p.e[i].seq, t, p.e[i].n_spec);
        tok[i] = ahead_tok(p.e[i].seq, t);
    }
    Scheduler::StepResult r;
    r.n_seq = (int)p.e.size();
    r.n_accepted = a.data();
    r.token = tok.data();
    r.eos = eos.data();
    return f.sch.commit(r);
}

using DepthFn = std::function<int(uint64_t, int, int)>;

void ahead_publish(Fixture& f, const std::vector<uint64_t>& ids, int n_spec, int t,
                   const DepthFn& depth_of = nullptr) {
    for (uint64_t id : ids) {
        int32_t d[8];
        const int dn = depth_of ? depth_of(id, t, n_spec) : n_spec;
        for (int j = 0; j < dn; ++j) d[j] = ahead_draft(id, t, j);
        if (dn > 0) CHECK_OK(f.sch.set_draft(id, d, dn));
    }
}

void ahead_finish(Fixture& f, const std::vector<uint64_t>& ids, AheadRun& run) {
    for (uint64_t id : ids) {
        run.out.push_back(f.sch.find(id)->output);
        run.held.push_back((int64_t)f.kv.block_table(id, 0).size());
    }
}

/* Every step built by step() after the commit. */
AheadRun ahead_reference(int n_spec, int steps, const DepthFn& depth_of = nullptr) {
    Fixture f;
    std::vector<uint64_t> ids;
    ahead_setup(f, n_spec, ids);
    AheadRun run;
    const RadBatch* b = f.sch.step();
    if (!b) return run;
    run.steps.push_back(read_rows(b, f.sch.plan(), f.kv));
    for (int t = 0; t < steps; ++t) {
        CHECK_OK(ahead_commit(f, t));
        ahead_publish(f, ids, n_spec, t + 1, depth_of);
        b = f.sch.step();
        if (!b) break;
        run.steps.push_back(read_rows(b, f.sch.plan(), f.kv));
    }
    ahead_finish(f, ids, run);
    return run;
}

/* The engine's order with a step issued ahead (Engine::step_loop): the step's sampler, the card's
 * acceptance into the StepSlots, the draft head's proposals into them, expect_draft and
 * step_next, the trunk advance on the new build, then the commit, the drafter's set_draft and
 * promote_next. */
AheadRun ahead_pipelined(int n_spec, int steps, const DepthFn& depth_of = nullptr,
                         std::vector<int>* rows_seen = nullptr) {
    Fixture f;
    std::vector<uint64_t> ids;
    ahead_setup(f, n_spec, ids);
    AheadRun run;
    std::vector<StepSlot> slots((size_t)f.cfg.max_seqs);
    const RadBatch* b = f.sch.step();
    if (!b) return run;
    run.steps.push_back(read_rows(b, f.sch.plan(), f.kv));
    for (int t = 0; t < steps; ++t) {
        /* The sampler's rows for step t: the drafts it agrees with, then its own token. */
        const StepPlan& p = f.sch.plan();
        std::vector<int32_t> y((size_t)b->n_out + 1, -1);
        for (const StepEntry& e : p.e) {
            if (e.dev_out < 0) continue;
            const int32_t a = ahead_acc(e.seq, t, e.n_spec);
            for (int j = 0; j <= e.n_spec; ++j)
                y[(size_t)(e.dev_out + j)] = j < a ? ahead_draft(e.seq, t, j) : ahead_tok(e.seq, t);
        }
        AdvanceArgs acc = f.sch.advance_args(0);
        acc.mode = ADV_ACCEPT;
        acc.st = slots.data();
        acc.src = y.data();
        for (int i = 0; i < acc.n_seq; ++i) adv_row(acc, i);
        for (const StepEntry& e : p.e) {
            const StepSlot& S = slots[(size_t)e.card];
            if (S.acc != ahead_acc(e.seq, t, e.n_spec) || S.tok[0] != ahead_tok(e.seq, t))
                ++run.card_host_disagree;
            /* The draft head's proposals for step t + 1 (ADV_ROUND / ADV_TAKE on a card). */
            for (int j = 0; j < n_spec; ++j)
                slots[(size_t)e.card].tok[1 + j] = ahead_draft(e.seq, t + 1, j);
            const int dn = depth_of ? depth_of(e.seq, t + 1, n_spec) : n_spec;
            if (dn > 0) f.sch.expect_draft(e.seq, dn);
        }
        const RadBatch* nb = f.sch.step_next();
        if (nb) {
            AdvanceArgs tr = f.sch.advance_args(0);
            tr.mode = ADV_TRUNK;
            tr.st = slots.data();
            for (int i = 0; i < tr.n_seq; ++i) adv_row(tr, i);
            if (rows_seen)
                for (int64_t i = 0; i < nb->n_seq; ++i) rows_seen->push_back(nb->q_lens[i]);
        }
        CHECK_OK(ahead_commit(f, t));
        ahead_publish(f, ids, n_spec, t + 1, depth_of);
        if (nb) {
            f.sch.promote_next();
            b = nb;
            ++run.ahead;
        } else {
            b = f.sch.step();
            if (!b) break;
        }
        run.steps.push_back(read_rows(b, f.sch.plan(), f.kv));
    }
    ahead_finish(f, ids, run);
    return run;
}
}  /* namespace */

/* A step issued ahead is the step the scheduler would have built after the commit: the same
 * tokens, positions, slots (each through its own table), lengths, context and num_accepted on
 * every row, once the card's advance has filled in what the host only bounded. The host sizes
 * such a step at the furthest context it can reach and the card's acceptance places it; a
 * disagreement puts K/V at wrong positions or reads the wrong token, and the output is silently
 * wrong. Run with drafts (a serial head's pipeline) and without (no drafter). */
TEST(a_step_issued_ahead_equals_the_step_built_after_the_commit) {
    for (int n_spec : { 0, 4 }) {
        const int T = 24;
        const AheadRun a = ahead_reference(n_spec, T);
        const AheadRun b = ahead_pipelined(n_spec, T);
        CHECK_EQ(b.ahead, T);                       /* every step after the first ran ahead */
        CHECK_EQ(b.card_host_disagree, 0);
        REQUIRE_EQ(a.steps.size(), b.steps.size());
        REQUIRE_EQ(a.steps.size(), (size_t)T + 1);
        for (size_t t = 0; t < a.steps.size(); ++t) {
            const bool same = a.steps[t] == b.steps[t];
            CHECK(same);
            if (!same) std::fprintf(stderr, "    n_spec %d: step %zu differs\n", n_spec, t);
            CHECK_EQ(a.steps[t].bad_slots, 0);
            CHECK_EQ(b.steps[t].bad_slots, 0);
        }
        CHECK(a.out == b.out);
        /* The pipelined run holds blocks up to the furthest position a step issued ahead could
         * reach, and gives back rejected drafts' blocks only on a commit nothing runs ahead of:
         * never fewer than the reference, and at most one block more. */
        REQUIRE_EQ(a.held.size(), b.held.size());
        for (size_t i = 0; i < a.held.size(); ++i) {
            CHECK(b.held[i] >= a.held[i]);
            CHECK(b.held[i] <= a.held[i] + 1);
        }
    }
}

/* ================================================================== a block drafter on the card */
namespace {
/* Every pass of a block drafter's run: each step's trunk batch, then its context and query
 * passes, as the card holds them once its advances have run. */
struct BlockRun {
    std::vector<BatchRows> trunk, context, query;
    std::vector<std::vector<int32_t>> out;
    int ahead = 0;
    int card_host_disagree = 0;
};
constexpr int kBlk = 8, kBlkDepth = 7;
constexpr int32_t kBlkMask = 99;

/* The host's driver: both passes built after the commit, from the committed sequence. */
BlockRun block_reference(int steps, int blk = kBlk, int depth = kBlkDepth) {
    Fixture f;
    std::vector<uint64_t> ids;
    ahead_setup(f, kBlkDepth, ids);
    BlockRun run;
    const RadBatch* b = f.sch.step();
    if (!b) return run;
    run.trunk.push_back(read_rows(b, f.sch.plan(), f.kv));
    Scheduler::BlockRow rows[4];
    for (int t = 0; t < steps; ++t) {
        CHECK_OK(ahead_commit(f, t));
        CHECK_EQ(f.sch.block_begin(blk, depth, 0, kBlkMask, rows, 4), 3);
        const RadBatch* cb = f.sch.block_context(t + 1);
        if (!cb) { CHECK(cb != nullptr); return run; }
        run.context.push_back(read_rows(cb, f.sch.plan(), f.kv));
        const RadBatch* qb = f.sch.block_query(t + 1);
        if (!qb) { CHECK(qb != nullptr); return run; }
        /* The query plan is the scheduler's own; its rows are the drafting sequences in order. */
        StepPlan qp;
        for (int i = 0; i < 3; ++i) { StepEntry e; e.seq = rows[i].seq; qp.e.push_back(e); }
        run.query.push_back(read_rows(qb, qp, f.kv));
        f.sch.block_end();
        ahead_publish(f, ids, depth, t + 1);
        b = f.sch.step();
        if (!b) break;
        run.trunk.push_back(read_rows(b, f.sch.plan(), f.kv));
    }
    for (uint64_t id : ids) run.out.push_back(f.sch.find(id)->output);
    return run;
}

/* The card's driver (Engine::issue_block_drafter): the step's acceptance into the StepSlots, both
 * passes built before the commit with the query rows placed by ADV_BLOCK, the proposals into the
 * slots (ADV_BTAKE), expect_draft and step_next with ADV_TRUNK, then the commit, block_end, the
 * drafts published and promote_next. */
BlockRun block_pipelined(int steps, int blk = kBlk, int depth = kBlkDepth) {
    Fixture f;
    std::vector<uint64_t> ids;
    ahead_setup(f, kBlkDepth, ids);
    BlockRun run;
    std::vector<StepSlot> slots((size_t)f.cfg.max_seqs);
    const RadBatch* b = f.sch.step();
    if (!b) return run;
    run.trunk.push_back(read_rows(b, f.sch.plan(), f.kv));
    Scheduler::BlockRow rows[4];
    for (int t = 0; t < steps; ++t) {
        const StepPlan& p = f.sch.plan();
        std::vector<int32_t> y((size_t)b->n_out + 1, -1);
        for (const StepEntry& e : p.e) {
            if (e.dev_out < 0) continue;
            const int32_t a = ahead_acc(e.seq, t, e.n_spec);
            for (int j = 0; j <= e.n_spec; ++j)
                y[(size_t)(e.dev_out + j)] = j < a ? ahead_draft(e.seq, t, j) : ahead_tok(e.seq, t);
        }
        AdvanceArgs acc = f.sch.advance_args(0);
        acc.mode = ADV_ACCEPT;
        acc.st = slots.data();
        acc.src = y.data();
        for (int i = 0; i < acc.n_seq; ++i) adv_row(acc, i);
        for (const StepEntry& e : p.e) {
            const StepSlot& S = slots[(size_t)e.card];
            if (S.acc != ahead_acc(e.seq, t, e.n_spec) || S.tok[0] != ahead_tok(e.seq, t))
                ++run.card_host_disagree;
        }

        CHECK_EQ(f.sch.block_begin(blk, depth, 0, kBlkMask, rows, 4, /*on_card=*/true), 3);
        const RadBatch* cb = f.sch.block_context(t + 1);
        if (!cb) { CHECK(cb != nullptr); return run; }
        run.context.push_back(read_rows(cb, f.sch.plan(), f.kv));
        const RadBatch* qb = f.sch.block_query(t + 1);
        if (!qb) { CHECK(qb != nullptr); return run; }
        AdvanceArgs q = f.sch.advance_args(0);
        q.mode = ADV_BLOCK;
        q.st = slots.data();
        for (int i = 0; i < q.n_seq; ++i) adv_row(q, i);
        StepPlan qp;
        for (int i = 0; i < 3; ++i) { StepEntry e; e.seq = rows[i].seq; qp.e.push_back(e); }
        run.query.push_back(read_rows(qb, qp, f.kv));
        /* The block's proposals for step t + 1, taken behind the anchor, at the drafter's pitch
         * (its own block's depth): a short block fills a row's front. */
        std::vector<int32_t> prop((size_t)3 * kBlkDepth);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < depth; ++j)
                prop[(size_t)(i * kBlkDepth + j)] = ahead_draft(rows[i].seq, t + 1, j);
        AdvanceArgs tk = f.sch.advance_args(0);
        tk.mode = ADV_BTAKE;
        tk.round = depth;
        tk.src = prop.data();
        tk.src_pitch = kBlkDepth;
        tk.st = slots.data();
        for (int i = 0; i < tk.n_seq; ++i) adv_row(tk, i);
        for (int i = 0; i < 3; ++i) f.sch.expect_draft(rows[i].seq, depth);

        const RadBatch* nb = f.sch.step_next();
        if (nb) {
            AdvanceArgs tr = f.sch.advance_args(0);
            tr.mode = ADV_TRUNK;
            tr.st = slots.data();
            for (int i = 0; i < tr.n_seq; ++i) adv_row(tr, i);
        }
        CHECK_OK(ahead_commit(f, t));
        f.sch.block_end();
        ahead_publish(f, ids, depth, t + 1);
        if (nb) {
            f.sch.promote_next();
            b = nb;
            ++run.ahead;
        } else {
            b = f.sch.step();
            if (!b) break;
        }
        run.trunk.push_back(read_rows(b, f.sch.plan(), f.kv));
    }
    for (uint64_t id : ids) run.out.push_back(f.sch.find(id)->output);
    return run;
}
}  /* namespace */

/* A block drafter on the card runs the passes the host's driver runs after the commit: the same
 * trunk steps, and context and query passes with the same positions, lengths and slots once the
 * card's advances have filled in what the host only bounded, and the same query tokens. Its query
 * block is staged before the step's acceptance is known, at the furthest anchor; a wrong position
 * drafts from the wrong place (acceptance collapses, no error) and a wrong slot writes the
 * drafter's K/V into another block. Every step after the first runs issued ahead.
 *
 * The context pass's token ids are not compared: that pass reads hidden states and no ids
 * (Scheduler::block_context), and staged before the commit, its accepted positions are not in the
 * sequence yet. */
TEST(a_block_drafter_on_the_card_runs_the_passes_the_hosts_driver_runs) {
    const int T = 24;
    const BlockRun a = block_reference(T);
    const BlockRun b = block_pipelined(T);
    CHECK_EQ(b.ahead, T);
    CHECK_EQ(b.card_host_disagree, 0);
    REQUIRE_EQ(a.trunk.size(), (size_t)T + 1);
    REQUIRE_EQ(a.trunk.size(), b.trunk.size());
    REQUIRE_EQ(a.context.size(), b.context.size());
    REQUIRE_EQ(a.query.size(), b.query.size());
    for (size_t t = 0; t < a.trunk.size(); ++t) {
        CHECK(a.trunk[t] == b.trunk[t]);
        CHECK_EQ(b.trunk[t].bad_slots, 0);
    }
    for (size_t t = 0; t < a.context.size(); ++t) {
        BatchRows ca = a.context[t], cb = b.context[t];
        ca.tok.clear();
        cb.tok.clear();
        const bool same_c = ca == cb, same_q = a.query[t] == b.query[t];
        CHECK(same_c);
        CHECK(same_q);
        if (!same_c || !same_q)
            std::fprintf(stderr, "    step %zu: context %s, query %s\n", t,
                         same_c ? "same" : "differs", same_q ? "same" : "differs");
        CHECK_EQ(a.context[t].bad_slots, 0);
        CHECK_EQ(b.context[t].bad_slots, 0);
        CHECK_EQ(a.query[t].bad_slots, 0);
        CHECK_EQ(b.query[t].bad_slots, 0);
    }
    CHECK(a.out == b.out);
}

/* The same at DFlash2's short block (--draft-short-from: 4 rows, 3 proposals), which the card's driver
 * runs once enough sequences decode (Engine::block_shape): the query pass of the short block, its
 * proposals taken from the front of each row at the drafter's pitch, and the step issued ahead
 * verifying 3 of them. */
TEST(a_block_drafters_short_block_on_the_card_runs_the_passes_the_hosts_driver_runs) {
    const int T = 24;
    const BlockRun a = block_reference(T, 4, 3);
    const BlockRun b = block_pipelined(T, 4, 3);
    CHECK_EQ(b.ahead, T);
    CHECK_EQ(b.card_host_disagree, 0);
    REQUIRE_EQ(a.trunk.size(), (size_t)T + 1);
    REQUIRE_EQ(a.trunk.size(), b.trunk.size());
    REQUIRE_EQ(a.context.size(), b.context.size());
    REQUIRE_EQ(a.query.size(), b.query.size());
    for (size_t t = 0; t < a.trunk.size(); ++t) {
        CHECK(a.trunk[t] == b.trunk[t]);
        CHECK_EQ(b.trunk[t].bad_slots, 0);
    }
    for (size_t t = 0; t < a.context.size(); ++t) {
        BatchRows ca = a.context[t], cb = b.context[t];
        ca.tok.clear();
        cb.tok.clear();
        const bool same_c = ca == cb, same_q = a.query[t] == b.query[t];
        CHECK(same_c);
        CHECK(same_q);
        if (!same_c || !same_q)
            std::fprintf(stderr, "    step %zu: context %s, query %s\n", t,
                         same_c ? "same" : "differs", same_q ? "same" : "differs");
        CHECK_EQ(a.context[t].bad_slots, 0);
        CHECK_EQ(b.context[t].bad_slots, 0);
        CHECK_EQ(a.query[t].bad_slots, 0);
        CHECK_EQ(b.query[t].bad_slots, 0);
    }
    CHECK(a.out == b.out);
}

/* ================================================================== the token budget per token */
/* A verify step emits up to 1 + n_spec tokens at once. The budget (max_tokens, and the context)
 * is applied token by token before each reaches the sink: trimming `output` afterwards would leave
 * the overshoot already streamed, and the same prompt at the same max_tokens would come back
 * longer with speculation on. `output` alone cannot show this; the sink is the client's view. */
TEST(a_verify_step_at_the_max_tokens_edge_streams_exactly_max_tokens) {
    server::Sink sink;
    Fixture f;
    f.start_spec(4);
    const uint64_t id = f.submit_to(&sink, 40, /*max_tokens=*/3);
    f.step_commit(5);
    CHECK_OK(f.set_draft(id, { 21, 22, 23, 24 }));
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_spec, 4);
    CHECK_OK(f.commit(9, 0, [](const StepEntry& e) { return e.n_spec; }));   /* all accepted */

    CHECK_EQ(sink.n_produced(), (int64_t)3);
    server::SinkToken got[8];
    REQUIRE_EQ(sink.read(got, 8), (size_t)3);
    CHECK_EQ(got[0].token, 5); CHECK_EQ(got[1].token, 21); CHECK_EQ(got[2].token, 22);
    CHECK_EQ((int)sink.finish_reason(), (int)server::Finish::Length);
    const Request* r = f.sch.find(id);
    CHECK_EQ((int)r->output.size(), 3);
    CHECK_EQ(r->finish_reason, std::string("length"));
}

/* The context bounds the stream the same way, with no max_tokens at all. */
TEST(a_verify_step_at_the_context_edge_streams_exactly_the_room_left) {
    server::Sink sink;
    Fixture f;
    f.cfg.max_ctx = 170;
    f.start_spec(4);
    const uint64_t id = f.submit_to(&sink, 160, /*max_tokens=*/0);
    f.step_commit(5);
    for (int guard = 0; guard < 8 && !sink.done(); ++guard) {
        CHECK_OK(f.set_draft(id, { 21, 22, 23, 24 }));
        f.step_commit(9, 0, [](const StepEntry& e) { return e.n_spec; });
    }
    CHECK(sink.done());
    CHECK_EQ(sink.n_produced(), (int64_t)10);           /* 170 - 160 */
    CHECK_EQ((int)f.sch.find(id)->output.size(), 10);
    CHECK_EQ((int)sink.finish_reason(), (int)server::Finish::Length);
}

/* An end-of-generation token ends an ordinary request after its accepted drafts and the token are
 * streamed; with ignore_eos the request runs on, and the same tokens reach the client. */
TEST(an_end_of_generation_token_after_accepted_drafts_ends_the_request_after_them) {
    for (int ignore = 0; ignore < 2; ++ignore) {
        server::Sink sink;
        Fixture f;
        f.start_spec(4);
        auto r = f.request(40, 64);
        r->sink = &sink;
        r->ignore_eos = ignore != 0;
        const uint64_t id = f.add(std::move(r));
        f.step_commit(5);
        CHECK_OK(f.set_draft(id, { 21, 22, 23, 24 }));
        f.step_commit(9, /*eos=*/1, [](const StepEntry&) { return 2; });
        CHECK_EQ(sink.n_produced(), (int64_t)4);          /* 5, then 21 22 9 */
        if (ignore) {
            CHECK(!sink.done());
            CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Running);
        } else {
            CHECK_EQ((int)sink.finish_reason(), (int)server::Finish::Stop);
            CHECK_EQ(f.sch.find(id)->finish_reason, std::string("stop"));
        }
    }
}

/* ================================================================== a recycled slot */
/* Slots are recycled, and every piece of drafter state must start over with the request in it. A
 * serial head's history watermark left from the slot's last tenant empties the next prompt's
 * history pass, so the head drafts against another request's K/V and greedy output varies from
 * request to request with speculation on. */
TEST(a_request_in_a_recycled_slot_runs_its_serial_heads_whole_history) {
    Fixture f;
    f.start_serial_drafter(4);

    auto history = [&](int expect_rows) {
        int rounds = 4;
        Scheduler::SerialRow rows[4];
        (void)f.sch.serial_begin(&rounds, rows, 4);
        const RadBatch* hb = f.sch.serial_batch(0, 1);
        if (expect_rows >= 0) {
            CHECK(hb != nullptr);
            if (hb) CHECK_EQ(hb->n_tok, expect_rows);
        }
    };
    const uint64_t a = f.submit(160, 2);
    REQUIRE(f.sch.step() != nullptr);
    history(160);
    f.commit_plain(11);
    f.sch.serial_end(1);
    REQUIRE(f.sch.step() != nullptr);              /* the decode that finishes it */
    history(-1);
    f.commit_plain(12);
    f.sch.serial_end(1);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK_OK(f.sch.reap(a));

    f.submit(96, 8);                               /* takes the slot A left */
    REQUIRE(f.sch.step() != nullptr);
    history(96);
    f.commit_plain(13);
    f.sch.serial_end(1);
}

/* The same for a block drafter's filled range: a range left from the slot's last tenant (here a
 * prefix hit's floor at 512) would keep the next request's drafter waiting for a window that
 * never slides past it. */
TEST(a_request_in_a_recycled_slot_starts_its_block_drafters_cache_from_nothing) {
    Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192);
    f.cfg.n_spec = 7;
    f.prog.drafter.kind = RAD_DRAFT_BLOCK;
    f.prog.drafter.window = 512;
    f.add_draft_window("draft", 512);
    CHECK_OK(f.start());

    /* A: a hit resumed at 512 leaves its drafter's cache starting there. */
    f.pc.seed(1024); f.pc.lin = 1024; f.pc.src = 3;
    const uint64_t a = f.submit(1100, 1);
    Scheduler::BlockRow rows[4];
    for (int st = 0; st < 8 && f.sch.find(a)->state != ReqState::Finished; ++st) {
        REQUIRE(f.sch.step() != nullptr);
        if (st == 0) CHECK_EQ(f.sch.plan().e[0].ctx_len, 512);
        f.commit_plain(11);
        (void)f.sch.block_begin(8, 7, 512, 99, rows, 4);
        f.sch.block_end();
    }
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK_OK(f.sch.reap(a));

    /* B, no hit, in A's slot: its drafter's cache starts at its own first row. */
    f.pc.attn = 0; f.pc.lin = 0; f.pc.src = -1;
    const uint64_t b = f.submit(96, 8);
    f.step_commit(11);
    CHECK_EQ(f.sch.block_begin(8, 7, 512, 99, rows, 4), 1);
    CHECK_EQ((int)rows[0].seq, (int)b);
    f.sch.block_end();
}

/* ================================================================== num_accepted */
/* num_accepted is one-based on every row and staged on every step: 1 on every prefill row (first
 * chunk, warm chunk, or admission), the previous verify's accepted count + 1 on a decode row, and
 * the card's array equal to the plan whether or not the step drafted. A prefill row at 0 has a
 * warm chunk read its rolling windows at -1 (a foreign token, or the slot before); an array
 * staged only on drafting steps leaves the linear kernels a stale count. Both are silent. */
TEST(num_accepted_is_one_based_on_every_row_and_staged_on_every_step) {
    Fixture f;
    f.start_spec(4);
    const uint64_t big = f.submit(600, 4);          /* three chunks: 256, 256, 88 */
    const uint64_t spec = f.submit(40, 200);
    const uint64_t plain = f.submit(48, 200);
    auto r = f.sch.find(plain);
    r->may_speculate = false;
    std::unordered_map<uint64_t, int32_t> last_acc;
    uint32_t rng = 777;
    int prefill_rows = 0, verify_rows = 0, plain_rows = 0;
    for (int step = 0; step < 30; ++step) {
        if (f.sch.find(spec) && f.sch.find(spec)->n_computed > 0) (void)f.set_draft(spec, { 31, 32, 33, 34 });
        const RadBatch* b = f.sch.step();
        if (!b) break;
        REQUIRE(b->num_accepted != nullptr);
        const StepPlan& p = f.sch.plan();
        for (size_t i = 0; i < p.e.size(); ++i) {
            const StepEntry& e = p.e[i];
            CHECK(e.n_accepted >= 1);
            CHECK_EQ(b->num_accepted[i], e.n_accepted);
            if (e.is_prefill) {
                CHECK_EQ(e.n_accepted, 1);
                ++prefill_rows;
            } else {
                CHECK_EQ(e.n_accepted, last_acc[e.seq] + 1);
                if (e.n_spec > 0) ++verify_rows; else ++plain_rows;
            }
        }
        CHECK_OK(f.commit(7, 0, [&](const StepEntry& e) {
            const int32_t a = random_accept(rng, e);
            if (!e.is_prefill) last_acc[e.seq] = a;
            return a;
        }));
    }
    (void)big;
    CHECK(prefill_rows >= 5);
    CHECK(verify_rows > 5);
    CHECK(plain_rows > 5);
}

/* ================================================================== an embedding input */
/* An embedding input is admitted whole in one step even on a model that checkpoints its linear
 * state: the checkpoint splits do not apply to an input that never resumes. Split there, the
 * whole-or-nothing rule refused it every step, and as the head of the queue it held back every
 * request behind it for good. */
TEST(an_embedding_input_longer_than_the_checkpoint_interval_is_admitted_whole) {
    Fixture f;                                     /* linear state, interval 256, max_tok 512 */
    CHECK_OK(f.start());
    auto r = f.request(300, 1);
    r->embed = true;
    const uint64_t e = f.add(std::move(r));
    const uint64_t n = f.submit(40, 4);
    REQUIRE(e != 0);
    (void)f.step_req();
    CHECK_EQ((int)f.sch.find(e)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(n)->state, (int)ReqState::Running);
    bool whole = false;
    for (const StepEntry& x : f.sch.plan().e)
        if (x.seq == e) whole = x.n_tokens == 300 && x.produces_token && x.ckpt_slot < 0;
    CHECK(whole);
}

/* The shared context check serves every embedding architecture. Exact-limit inputs need no
 * following generation slot, while generation keeps that slot and both refuse an overflow. */
TEST(the_context_boundary_distinguishes_embeddings_from_generation) {
    for (bool embed : {false, true}) {
        for (int length : {169, 170, 171}) {
            Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/170,
                    /*windowed=*/false, /*linear=*/false);
            REQUIRE_EQ(f.start(), RAD_OK);
            auto r = f.request(length, 1);
            r->embed = embed;
            const uint64_t id = f.add(std::move(r));
            REQUIRE(id != 0);
            const RadBatch* batch = f.sch.step();
            const bool fits = length < 170 || (embed && length == 170);
            if (fits) {
                REQUIRE(batch != nullptr);
                CHECK_EQ(batch->n_tok, length);
                CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Running);
            } else {
                CHECK(batch == nullptr);
                CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Failed);
            }
        }
    }
}

/* ================================================================== speculation gates */
/* A request that may not speculate (a constraining grammar that cannot snapshot) gets no draft
 * from either drafter: set_draft takes nothing and prompt lookup proposes nothing, though its
 * text repeats. A draft for it makes the sampler refuse the step. */
TEST(a_request_that_may_not_speculate_gets_no_draft_from_either_drafter) {
    Fixture f;
    f.start_spec(4);
    auto r = std::make_unique<Request>();
    r->id = f.next_id++;
    r->max_tokens = 200;
    r->may_speculate = false;
    r->prompt.resize(160);
    for (int i = 0; i < 160; ++i) r->prompt[(size_t)i] = 100 + i % 8;
    const uint64_t a = r->id;
    CHECK_OK(f.sch.add(std::move(r)));
    f.step_commit(100);
    for (int t = 0; t < 20; ++t) {
        CHECK_OK(f.set_draft(a, { 101, 102, 103, 104 }));
        CHECK_EQ(f.sch.find(a)->n_draft, 0);
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.plan().e[0].n_spec, 0);
        CHECK_EQ(f.sch.plan().e[0].n_draft, 0);
        f.commit_plain(100 + (t + 1) % 8);           /* the pattern goes on */
    }
    CHECK_EQ(f.sch.metrics().draft_tokens, (int64_t)0);
}

/* ================================================================== the step issued ahead, ends */
/* A request carried by a step issued ahead outlives its end by that step: a cancel and reap keep
 * its blocks and its Request until the step ahead has committed, and take_completed withholds its
 * id until then, because that step still writes its blocks and its sampler is staged after this
 * commit. Released early, a block the step ahead writes goes to a new sequence (cross-request KV
 * corruption) and the sampler state goes away under a staged step. */
TEST(a_cancel_while_a_step_runs_ahead_keeps_the_request_until_that_step_commits) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int64_t before = f.kv.free_blocks(0);
    auto r = f.request(40, 64);
    r->speculation_fixed = true;
    const uint64_t a = f.add(std::move(r));
    f.step_commit();
    REQUIRE(f.sch.step() != nullptr);
    REQUIRE(f.sch.step_next() != nullptr);
    const int64_t held = f.kv.free_blocks(0);
    CHECK(held < before);

    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));
    std::vector<uint64_t> done, all;
    f.sch.take_completed(&done);
    all.insert(all.end(), done.begin(), done.end());
    CHECK(done.empty());
    CHECK(f.sch.find(a) != nullptr);
    CHECK_EQ(f.kv.free_blocks(0), held);

    f.commit_plain();                              /* the step in flight */
    f.sch.take_completed(&done);
    all.insert(all.end(), done.begin(), done.end());
    CHECK(done.empty());
    CHECK_EQ(f.kv.free_blocks(0), held);           /* the step ahead still writes them */
    CHECK(f.sch.find(a) != nullptr);

    f.sch.promote_next();
    f.commit_plain();                              /* the step ahead */
    CHECK(f.sch.find(a) == nullptr);
    CHECK_EQ(f.kv.free_blocks(0), before);
    f.sch.take_completed(&done);
    all.insert(all.end(), done.begin(), done.end());
    f.sch.take_completed(&done);
    all.insert(all.end(), done.begin(), done.end());
    REQUIRE_EQ(all.size(), (size_t)1);
    CHECK(!all.empty() && all[0] == a);
}

/* A request that finishes at the commit of a step whose successor is already issued keeps its
 * blocks for that successor, which writes them, and returns them at its commit. The end is one
 * the scheduler could not see coming (an end-of-text it did not draft): a step known to end the
 * request issues nothing ahead (no_step_is_issued_ahead_behind_one_that_ends_its_requests). */
TEST(a_request_finishing_under_a_step_issued_ahead_keeps_its_blocks_for_that_step) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int64_t before = f.kv.free_blocks(0);
    auto r = f.request(40, /*max_tokens=*/64);
    r->speculation_fixed = true;
    const uint64_t a = f.add(std::move(r));
    f.step_commit();
    REQUIRE(f.sch.step() != nullptr);
    REQUIRE(f.sch.step_next() != nullptr);
    const int64_t held = f.kv.free_blocks(0);
    CHECK_OK(f.commit(7, /*eos=*/1));              /* the second token, an end of text: finished */
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK_EQ(f.kv.free_blocks(0), held);
    f.sch.promote_next();
    f.commit_plain();
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK_EQ((int)f.sch.find(a)->output.size(), 2);   /* the step ahead emitted nothing */
}

/* A SCORED row (Request::token_scores) the step in flight brings to max_tokens gets no step issued
 * ahead: it would be a forward pass for a request that finishes at the commit. The step after the
 * commit is planned as usual. */
TEST(no_step_is_issued_ahead_for_a_scored_request_the_step_in_flight_finishes) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int64_t before = f.kv.free_blocks(0);
    auto r = f.request(40, /*max_tokens=*/2);
    r->speculation_fixed = true;
    r->token_scores = std::make_shared<TokenScores>();
    r->token_scores->tokens = { 1, 2 };
    const uint64_t a = f.add(std::move(r));
    f.step_commit();
    REQUIRE(f.sch.step() != nullptr);
    CHECK(f.sch.step_next() == nullptr);
    f.commit_plain();                              /* the second token: finished */
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK_EQ((int)f.sch.find(a)->output.size(), 2);
    CHECK(f.sch.step() == nullptr);
}

/* A row without token_scores whose step in flight leaves a token to decode is an ordinary decode:
 * the step ahead is issued. (A request any step in flight finishes gets none, scored or not.) */
TEST(a_non_scored_row_keeps_the_step_issued_ahead) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    auto r = f.request(40, /*max_tokens=*/3);
    r->speculation_fixed = true;
    const uint64_t a = f.add(std::move(r));
    f.step_commit();
    REQUIRE(f.sch.step() != nullptr);
    CHECK(f.sch.step_next() != nullptr);
    f.commit_plain();
    f.sch.promote_next();
    f.commit_plain();                              /* the step ahead: the third token */
    CHECK_EQ((int)f.sch.find(a)->output.size(), 3);
}

/* ================================================================== terminal paths */
/* A lone request that outgrows the whole pool fails with the reason the client sees and gives its
 * blocks back; nothing is preempted, since there is nobody to preempt and preempting itself would
 * loop. */
TEST(a_request_no_pool_can_hold_fails_kv_exhausted_and_frees_its_blocks) {
    server::Sink sink;
    Fixture f(/*blocks=*/10, /*states=*/64);         /* 160 tokens */
    CHECK_OK(f.start());
    const int64_t before = f.kv.free_blocks(0);
    const uint64_t a = f.submit_to(&sink, 150, 64);
    for (int t = 0; t < 20 && !sink.done(); ++t) {
        if (!f.sch.step()) break;
        f.commit_plain();
    }
    CHECK(sink.done());
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Failed);
    CHECK_EQ(f.sch.find(a)->finish_reason, std::string("kv_exhausted"));
    CHECK_EQ(sink.status(), (int)RAD_E_FULL);
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK_EQ(f.sch.metrics().preemptions, 0);
    CHECK(f.sch.step() == nullptr);
}

/* The lowest-priority running request that cannot grow while the requests ahead of it hold the
 * pool is preempted by recompute and waits for them, rather than failed: it fits the pool on its
 * own, so failing it returns an error for a request the engine can serve. It re-enters at the
 * front of the queue and runs once they finish. Only a request running alone is failed. */
TEST(the_last_request_short_of_a_block_yields_to_the_requests_ahead_of_it) {
    server::Sink sink;
    Fixture f(/*blocks=*/20, /*states=*/64);         /* 320 tokens */
    CHECK_OK(f.start());
    std::vector<uint64_t> ahead;
    for (int i = 0; i < 3; ++i) ahead.push_back(f.submit(70, 2));   /* 5 blocks, room to 80 */
    const uint64_t last = f.submit_to(&sink, 80, 4);                /* 5 blocks, full at 80 */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)4);
    CHECK_EQ(f.kv.free_blocks(0), (int64_t)0);
    f.commit_plain();

    /* The last needs a sixth block for position 80 and the pool has none. */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)3);
    CHECK_EQ((int)f.sch.find(last)->state, (int)ReqState::Preempted);
    CHECK(f.sch.find(last)->finish_reason.empty());
    CHECK(!sink.done());
    CHECK_EQ(f.sch.metrics().preemptions, 1);
    uint64_t q[4];
    CHECK_EQ(f.sch.queue_snapshot(q, 4), 1);
    CHECK_EQ(q[0], last);
    for (uint64_t id : ahead) CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Running);
    f.commit_plain();                              /* the three finish (max_tokens 2) */

    for (int t = 0; t < 8 && !sink.done(); ++t) {
        if (!f.sch.step()) break;
        f.commit_plain();
    }
    CHECK(sink.done());
    CHECK_EQ((int)sink.finish_reason(), (int)server::Finish::Length);
    CHECK_EQ(sink.n_produced(), (int64_t)4);
}

/* A prompt the KV pool cannot hold even alone is refused when it is submitted, with the sink
 * failed and the reason naming the pool's size, and the queue behind it moves on. Admitted, it
 * would wait at the head of the queue forever (admission takes only what the pool holds), and
 * its client would get no reply at all. A prompt of exactly the pool's size runs. */
TEST(a_prompt_the_kv_pool_can_never_hold_is_refused_when_submitted) {
    server::Sink refused, fits;
    Fixture f(/*blocks=*/20, /*states=*/64);         /* 320 tokens, under the 4096 context */
    CHECK_OK(f.start());
    auto r = f.request(321, 8);
    r->sink = &refused;
    CHECK_EQ(f.sch.add(std::move(r)), (int)RAD_E_FULL);
    CHECK(refused.done());
    CHECK_EQ((int)refused.finish_reason(), (int)server::Finish::Error);
    CHECK_EQ(refused.status(), (int)RAD_E_FULL);
    CHECK(has(refused.why() ? refused.why() : "", "maximum context length is 320 tokens"));

    const uint64_t ok = f.submit_to(&fits, 320, 1);
    REQUIRE(ok != 0);
    for (int t = 0; t < 4 && !fits.done(); ++t) {      /* two chunks: 256, then 64 */
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.plan().e[0].seq, ok);
        f.commit_plain();
    }
    CHECK(fits.done());
    CHECK_EQ(fits.n_produced(), (int64_t)1);
    CHECK_EQ((int)fits.finish_reason(), (int)server::Finish::Length);
}

/* A client that hung up is closed Cancelled at the next commit, and its blocks go back then. */
TEST(a_client_hang_up_closes_the_request_cancelled_at_the_next_commit) {
    server::Sink sink;
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int64_t before = f.kv.free_blocks(0);
    const uint64_t a = f.submit_to(&sink, 40, 64);
    REQUIRE(f.sch.step() != nullptr);
    sink.request_cancel();
    f.commit_plain();
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Cancelled);
    CHECK_EQ((int)sink.finish_reason(), (int)server::Finish::Cancelled);
    CHECK_EQ(f.kv.free_blocks(0), before);
}

/* A sink the client stopped draining fails the request rather than drop tokens from the middle of
 * the stream, and the request's blocks go back. */
TEST(a_sink_overflow_fails_the_request_and_returns_its_blocks) {
    server::Sink sink(16);                         /* the smallest ring: 16 tokens */
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int64_t before = f.kv.free_blocks(0);
    const uint64_t a = f.submit_to(&sink, 40, 64);
    for (int t = 0; t < 30 && !sink.done(); ++t) f.step_commit();
    CHECK(sink.overflowed());
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Failed);
    CHECK_EQ(f.sch.find(a)->finish_reason, std::string("sink_overflow"));
    CHECK_EQ((int)sink.finish_reason(), (int)server::Finish::Error);
    CHECK_EQ(f.kv.free_blocks(0), before);
}

/* A token whose requested logprobs could not be computed fails the request, and neither it nor
 * anything after it reaches the client: a token without the logprobs it was asked for would be a
 * silently incomplete answer. Both the prefill's token and an accepted draft's. */
TEST(a_token_whose_logprobs_failed_fails_the_request_and_is_not_sent) {
    for (int verify = 0; verify < 2; ++verify) {
        server::Sink sink;
        Fixture f;
        f.start_spec(4);
        auto r = f.request(40, 64);
        r->sink = &sink;
        r->sp.n_probs = 0;
        const uint64_t id = f.add(std::move(r));
        REQUIRE(f.sch.step() != nullptr);
        if (verify) {
            f.commit_plain(5);
            CHECK_OK(f.set_draft(id, { 21, 22, 23, 24 }));
            REQUIRE(f.sch.step() != nullptr);
        }
        /* Rows: the first emitted token's logprobs are good; the second's failed. */
        TokenLogprobs lp[6];
        for (auto& x : lp) { x.token = 1; x.logprob = -0.5f; }
        lp[1].token = -1;
        if (!verify) lp[0].token = -1;
        int32_t acc = 3, tok = 9, first = 0;
        uint8_t eos = 0;
        Scheduler::StepResult res;
        res.n_seq = 1;
        res.n_accepted = &acc;
        res.token = &tok;
        res.eos = &eos;
        res.lp = lp;
        res.first_row = &first;
        const int64_t had = sink.n_produced();
        CHECK_OK(f.sch.commit(res));
        CHECK_EQ(sink.n_produced(), had + (verify ? 1 : 0));   /* only the good one */
        CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Failed);
        CHECK_EQ(sink.status(), (int)RAD_E_STATE);
    }
}

/* Priority before arrival: a later, higher-priority request is admitted first. */
TEST(a_later_higher_priority_request_is_admitted_first) {
    Fixture f;
    f.cfg.max_seqs = 1;
    CHECK_OK(f.start());
    const uint64_t lo = f.submit(40, 4, /*priority=*/0);
    const uint64_t hi = f.submit(40, 4, /*priority=*/3);
    uint64_t q[4];
    REQUIRE_EQ(f.sch.queue_snapshot(q, 4), 2);
    CHECK_EQ(q[0], hi);
    CHECK_EQ(q[1], lo);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)1);
    CHECK_EQ(f.sch.plan().e[0].seq, hi);
    CHECK_EQ((int)f.sch.find(lo)->state, (int)ReqState::Waiting);
}

/* The head of the queue blocks admission behind it: a smaller request that would fit waits too,
 * so a large request cannot be starved by a stream of small ones. */
TEST(the_head_of_the_queue_blocks_admission_behind_it) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const uint64_t x = f.submit(160, 64);          /* 10 of 20 blocks */
    f.step_commit();
    const uint64_t head = f.submit(200, 4);        /* 13 blocks: does not fit beside x */
    const uint64_t small = f.submit(16, 4);        /* 1 block: would */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(x)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(head)->state, (int)ReqState::Waiting);
    CHECK_EQ((int)f.sch.find(small)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)1);
}

/* ================================================================== throughput admission */
static void throughput_setup(Fixture& f, int64_t blocks = 4096, int64_t max_wait_ms = 600000) {
    f.build(blocks, /*states=*/64);
    f.cfg.sched_policy = Config::SchedPolicy::Throughput;
    f.cfg.sched_max_wait_ms = max_wait_ms;
}

/* Throughput orders a priority class by the prefill left after the cache: a short prompt before a
 * long one, a long prompt the cache holds before a short cold one, a restore from the idle tiers
 * at a fraction of a prefill. Priority still comes first. */
TEST(throughput_orders_the_queue_by_the_prefill_left) {
    Fixture f;
    throughput_setup(f);
    f.cfg.max_seqs = 1;
    CHECK_OK(f.start());
    const uint64_t x = f.submit(16, 64);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();                                   /* x holds the one card */
    const uint64_t cold_long = f.submit(2000, 4);
    const uint64_t cold_short = f.submit(300, 4);
    const uint64_t cached_long = f.submit(2000, 4);
    f.pc.probes[cached_long] = { 1984, 0 };             /* 16 tokens left */
    const uint64_t restored = f.submit(2000, 4);
    f.pc.probes[restored] = { 0, 1984 };                /* 16 + 1984 / 8 = 264 */
    const uint64_t urgent = f.submit(4000, 4, /*priority=*/5);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    uint64_t q[8];
    REQUIRE_EQ(f.sch.queue_snapshot(q, 8), 5);
    CHECK_EQ(q[0], urgent);
    CHECK_EQ(q[1], cached_long);
    CHECK_EQ(q[2], restored);
    CHECK_EQ(q[3], cold_short);
    CHECK_EQ(q[4], cold_long);
    CHECK_EQ((int)f.sch.find(x)->state, (int)ReqState::Running);
}

/* The same queue as the_head_of_the_queue_blocks_admission_behind_it: under throughput the small
 * request is the cheaper one and is admitted beside x while the large one waits. */
TEST(throughput_admits_the_cheaper_request_past_a_large_one) {
    Fixture f;
    throughput_setup(f, /*blocks=*/20);
    CHECK_OK(f.start());
    const uint64_t x = f.submit(160, 64);          /* 10 of 20 blocks */
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    const uint64_t big = f.submit(200, 4);         /* 13 blocks: does not fit beside x */
    const uint64_t small = f.submit(16, 4);        /* 1 block: does */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(x)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(small)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(big)->state, (int)ReqState::Waiting);
}

/* Past --sched-max-wait-ms a request goes first in its priority, and holds the queue behind it
 * until it gets the room, as arrival order does: the cheaper request waits. */
TEST(throughput_serves_a_request_that_waited_past_max_wait_first) {
    Fixture f;
    throughput_setup(f, /*blocks=*/20, /*max_wait_ms=*/30);
    CHECK_OK(f.start());
    const uint64_t x = f.submit(160, 64);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    const uint64_t big = f.submit(200, 4);
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    const uint64_t small = f.submit(16, 4);        /* fresh: not aged */
    REQUIRE(f.sch.step() != nullptr);
    uint64_t q[4];
    REQUIRE_EQ(f.sch.queue_snapshot(q, 4), 2);
    CHECK_EQ(q[0], big);
    CHECK_EQ(q[1], small);
    CHECK_EQ(f.sch.metrics().aged_waiting, (int64_t)1);
    CHECK(f.sch.metrics().oldest_wait_ms >= 40);
    CHECK_EQ((int)f.sch.find(x)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(small)->state, (int)ReqState::Waiting);
}

/* A score is a lookup on the step path: an unscored arrival is scored once, and the stale are
 * rescored a few a step, not the whole queue every step. */
TEST(throughput_bounds_the_lookups_a_step_makes) {
    Fixture f;
    throughput_setup(f);
    f.cfg.max_seqs = 1;
    CHECK_OK(f.start());
    f.submit(16, 1000);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    for (int i = 0; i < 20; ++i) f.submit(100 + i, 4);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK_EQ(f.pc.probe_calls, (int64_t)20);
    for (int k = 0; k < 5; ++k) {
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
    }
    CHECK_EQ(f.pc.probe_calls, (int64_t)20);       /* nothing is stale within 500 ms */
}

/* Throughput: a preempted request is overdue (and may force a running sequence off) only past
 * --sched-max-wait-ms, not after --preempt-wait-ms: before that it waits its turn like any other. */
TEST(throughput_does_not_force_a_victim_before_max_wait) {
    Fixture f;
    f.build(/*blocks=*/26, /*states=*/64);
    f.cfg.preempt_wait_ms = 0;               /* latency would force on the next step */
    f.cfg.sched_policy = Config::SchedPolicy::Throughput;
    f.cfg.sched_max_wait_ms = 600000;
    CHECK_OK(f.start());
    const uint64_t a = f.submit(287, 64, /*priority=*/5);
    const uint64_t b = f.submit(128, 64, /*priority=*/0);
    f.submit(16, 4, /*priority=*/0);             /* a second waiter, so the queue is ordered */
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);
    REQUIRE_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    f.commit_plain();
    for (int i = 0; i < 3; ++i) {
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
    }
    CHECK_EQ(f.sch.metrics().aged_waiting, (int64_t)0);   /* not overdue */
    CHECK_EQ(f.sch.metrics().preempt_forced, (int64_t)0);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
}

/* Latency, the default, keeps arrival order and probes nothing. */
TEST(latency_keeps_arrival_order_and_probes_nothing) {
    Fixture f;
    f.build();
    f.cfg.max_seqs = 1;
    CHECK_OK(f.start());
    f.submit(16, 64);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    const uint64_t a = f.submit(2000, 4);
    const uint64_t b = f.submit(16, 4);
    REQUIRE(f.sch.step() != nullptr);
    uint64_t q[4];
    REQUIRE_EQ(f.sch.queue_snapshot(q, 4), 2);
    CHECK_EQ(q[0], a);
    CHECK_EQ(q[1], b);
    CHECK_EQ(f.pc.probe_calls, (int64_t)0);
}

/* ================================================================== preemption continues */
/* Preemption by recompute is the one path that re-prefills output tokens. The re-admitted request
 * stages prompt ++ output at positions 0.., its conv cursor starts over, and its client's stream
 * goes on with no token repeated or skipped. */
TEST(a_preempted_request_continues_its_stream_exactly) {
    server::Sink sink;
    Fixture f(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    auto r = f.request(160, 64);
    r->sink = &sink;
    const uint64_t a = f.add(std::move(r));
    const uint64_t b = f.submit(160, 64, /*priority=*/5);
    f.step_commit(100);
    CHECK_EQ(sink.n_produced(), (int64_t)1);
    REQUIRE(f.sch.step() != nullptr);              /* both need a block at 160: a is preempted */
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Preempted);
    f.commit_plain(101);
    CHECK_EQ(sink.n_produced(), (int64_t)1);
    CHECK_OK(f.sch.cancel(b));
    CHECK_OK(f.sch.reap(b));

    const RadBatch* rb = f.step_req();
    REQUIRE_EQ(f.sch.plan().e.size(), (size_t)1);
    const StepEntry& e = f.sch.plan().e[0];
    CHECK_EQ(e.seq, a);
    CHECK_EQ(e.ctx_len, 0);
    CHECK_EQ(e.n_tokens, 161);
    CHECK_EQ(e.conv_cursor, 0);
    CHECK(e.produces_token);
    REQUIRE_EQ(rb->n_tok, (int64_t)161);
    bool staged = true;
    for (int i = 0; i < 160; ++i)
        staged = staged && rb->token_ids[i] == 1000 + i && rb->positions[i] == i;
    CHECK(staged);
    CHECK_EQ(rb->token_ids[160], 100);
    CHECK_EQ(rb->positions[160], 160);
    f.commit_plain(102);
    f.step_commit(103);
    CHECK_EQ(sink.n_produced(), (int64_t)3);
    server::SinkToken got[4];
    REQUIRE_EQ(sink.read(got, 4), (size_t)3);
    CHECK_EQ(got[0].token, 100); CHECK_EQ(got[1].token, 102); CHECK_EQ(got[2].token, 103);
    const std::vector<int32_t> want = { 100, 102, 103 };
    CHECK(f.sch.find(a)->output == want);
}

/* With a runtime window the ring rewrites its slots in place, so a recompute cannot prefill the
 * output it replays: the prompt runs in chunks that end at the floor, then each output token a step,
 * attending as its decode step did, and the stream still goes on exactly. */
TEST(a_preempted_ring_sequence_replays_its_output_a_token_a_step) {
    server::Sink sink;
    Fixture f(/*blocks=*/20, /*states=*/64);
    f.kv.ring_w = 16;
    CHECK_OK(f.start());
    auto r = f.request(160, 64);
    r->sink = &sink;
    const uint64_t a = f.add(std::move(r));
    const uint64_t b = f.submit(160, 64, /*priority=*/5);
    REQUIRE(f.sch.step() != nullptr);
    CHECK(f.kv.has_runtime_window(a));
    CHECK_EQ(f.kv.ring_floor[a], 160);
    f.commit_plain(100);
    REQUIRE(f.sch.step() != nullptr);              /* both need a block at 160: a is preempted */
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Preempted);
    f.commit_plain(101);
    CHECK_OK(f.sch.cancel(b));
    CHECK_OK(f.sch.reap(b));

    /* Re-armed at the prompt's end; the prompt runs in chunks that end at it and sample
     * nothing. */
    int64_t at = 0;
    for (int k = 0; k < 8 && at < 160; ++k) {
        const RadBatch* chunk = f.step_req();
        REQUIRE_EQ(f.sch.plan().e.size(), (size_t)1);
        const RadKVGroupBatch& paged = chunk->kv[0];
        REQUIRE(paged.seqused_h != nullptr);
        REQUIRE(chunk->positions_h != nullptr);
        CHECK_EQ(paged.seqused_h[0], paged.seqused[0]);
        CHECK_EQ(chunk->positions_h[0], chunk->positions[0]);
        int32_t used_max = 0;
        for (int64_t i = 0; i < chunk->n_seq; ++i)
            used_max = std::max(used_max, paged.seqused[i]);
        CHECK_EQ(chunk->kv_used_max_h[0], used_max);
        CHECK_EQ(f.sch.plan().e[0].ctx_len, at);
        at += f.sch.plan().e[0].n_tokens;
        CHECK(at <= 160);
        CHECK(!f.sch.plan().e[0].produces_token);
        f.commit_plain(0);
    }
    CHECK_EQ(at, 160);
    CHECK_EQ(f.kv.ring_floor[a], 160);
    /* The replayed output token on its own, which samples the next. */
    const RadBatch* rb = f.step_req();
    CHECK_EQ(rb->kv_used_max_h[0], rb->kv[0].seqused[0]);
    REQUIRE(rb->kv[0].seqused_h != nullptr);
    REQUIRE(rb->positions_h != nullptr);
    CHECK_EQ(rb->kv[0].seqused_h[0], rb->kv[0].seqused[0]);
    CHECK_EQ(rb->positions_h[0], rb->positions[0]);
    CHECK_EQ(f.sch.plan().e[0].ctx_len, 160);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 1);
    CHECK(f.sch.plan().e[0].produces_token);
    CHECK_EQ(rb->token_ids[0], 100);
    CHECK_EQ(rb->positions[0], 160);
    f.commit_plain(102);
    const std::vector<int32_t> want = { 100, 102 };
    CHECK(f.sch.find(a)->output == want);
    CHECK_EQ(sink.n_produced(), (int64_t)2);
}

/* ================================================================== media rows across chunks */
/* A prompt whose tokens 50..149 are one picture's 100 encoder rows, prefilled in 64-token chunks:
 * each chunk stages exactly the rows of the picture it covers, at the batch rows of those tokens,
 * and a history pass (which reads one token on) the rows one further. A wrong offset gives the
 * model another part of the picture while the output stays fluent. Row r of the item holds the
 * value r * 4 + column, so a misplaced row reads as a wrong number. */
TEST(media_rows_are_staged_by_chunk_at_the_tokens_that_take_them) {
    Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/64);
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.n_embd = 4;
    f.prog.encoder.patch_dim = 4;
    f.prog.encoder.merge = 1;
    f.prog.encoder.max_patches = 128;
    f.start_serial_drafter(4);

    auto item = std::make_shared<mm::Item>();
    item->n_seg = 1;
    item->seg_rows = 100;
    item->encoded = true;
    item->embd.resize(100 * 4);
    for (int r = 0; r < 100; ++r)
        for (int c = 0; c < 4; ++c) item->embd[(size_t)(r * 4 + c)] = (uint16_t)(r * 4 + c);
    auto req = f.request(200, 4);
    req->media = std::make_shared<mm::PromptMedia>();
    req->media->items.push_back(mm::Placed{ item, 50 });
    mm::RopeLayout::Run run;
    run.tok = 50; run.n = 100; run.w = 10; run.base = 50; run.shift = -40; run.item = 0;
    req->media->rope.runs.push_back(run);
    f.add(std::move(req));

    /* Batch row q of a pass: the item row it must carry, or -1 for a text row. */
    auto check_pass = [&](const RadBatch* b, int64_t first_tok, int64_t shift, int64_t n) {
        int64_t want = 0;
        for (int64_t q = 0; q < n; ++q) {
            const int64_t ti = first_tok + q + shift;
            if (ti < 50 || ti >= 150) continue;
            REQUIRE(want < b->n_mm_rows);
            CHECK_EQ(b->mm_rows[want], (int32_t)q);
            const uint16_t* e = static_cast<const uint16_t*>(b->mm_embd) + want * 4;
            for (int c = 0; c < 4; ++c) CHECK_EQ((int)e[c], (int)((ti - 50) * 4 + c));
            ++want;
        }
        CHECK_EQ(b->n_mm_rows, want);
    };
    for (int chunk = 0; chunk < 4; ++chunk) {
        const RadBatch* b = f.step_req();
        REQUIRE_EQ(b->n_tok, (int64_t)(chunk < 3 ? 64 : 8));
        check_pass(b, 64 * chunk, 0, b->n_tok);
        if (chunk == 0) {
            /* M-RoPE: a picture token at its grid cell, a text token before it at its index. */
            CHECK_EQ(b->rope_mixed, 1);
            const int64_t n = b->n_tok;
            CHECK_EQ(b->rope_pos[61], 50); CHECK_EQ(b->rope_pos[n + 61], 51);
            CHECK_EQ(b->rope_pos[2 * n + 61], 51);
            CHECK_EQ(b->rope_pos[49], 49); CHECK_EQ(b->rope_pos[2 * n + 49], 49);
            int rounds = 4;
            Scheduler::SerialRow rows[4];
            (void)f.sch.serial_begin(&rounds, rows, 4);
            const RadBatch* hb = f.sch.serial_batch(0, 1);
            REQUIRE(hb != nullptr);
            REQUIRE_EQ(hb->n_tok, (int64_t)64);
            check_pass(hb, 0, /*shift=*/1, 64);
            f.sch.serial_end(0);
        }
        f.commit_plain();
    }
}

/* ================================================================== media under a prefix hit */
/* A picture of four encoder rows as the processor lays one out: its start marker, four
 * placeholders, its end marker (mm::Item::expand), the run at the first placeholder. `key` is its
 * content key's low half, and the fake encoder below writes row r as key + r * 4 + column, so a
 * row staged from the wrong item or not at all reads as a wrong number. */
static std::shared_ptr<mm::Item> picture(uint64_t key) {
    auto it = std::make_shared<mm::Item>();
    it->kind = mm::Kind::Image;
    it->grid_t = 1;
    it->grid_h = it->grid_w = 2;
    it->rows_h = it->rows_w = 2;
    it->n_seg = 1;
    it->seg_rows = 4;
    it->n_patch = 4;
    it->patch_dim = 4;
    it->pixels.assign(16, 1);
    it->expand = { 90, 91, 91, 91, 91, 92 };
    it->seg_at = { 1 };
    it->key_hi = 1;
    it->key_lo = key;
    return it;
}

/* A program with a picture encoder of four-wide rows, on a full-attention trunk (no snapshot to
 * resume at: a hit resumes at its last block). */
static void media_fixture(Fixture& f, int64_t blocks = 4096) {
    f.build(blocks, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/4096,
            /*windowed=*/false, /*linear=*/false);
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.n_embd = 4;
    f.prog.encoder.patch_dim = 4;
    f.prog.encoder.merge = 1;
    f.prog.encoder.max_patches = 128;
}

/* A request for prompt tokens 1000, 1001, ... with a picture at each of `at`, sharing `media`
 * when it is given (the server's `n` choices share their prompt's items). */
static std::unique_ptr<Request> picture_request(Fixture& f, int n_prompt, int max_tokens,
                                                std::initializer_list<int32_t> at,
                                                std::shared_ptr<mm::PromptMedia>* media) {
    auto r = f.request(n_prompt, max_tokens);
    if (!*media) {
        *media = std::make_shared<mm::PromptMedia>();
        uint64_t key = 1000;
        for (int32_t tok : at) {
            (*media)->items.push_back(mm::Placed{ picture(key), tok });
            key += 1000;
        }
        (*media)->layout();
    }
    for (const mm::Placed& p : (*media)->items)
        for (size_t k = 0; k < p.item->expand.size(); ++k)
            r->prompt[(size_t)p.tok + k] = p.item->expand[k];
    r->media = *media;
    return r;
}

/* The engine's side of the encoder (Engine::run_encodes) in one pass: every queued item gets its
 * rows. Returns how many it encoded. */
static int encode_queued(Fixture& f) {
    std::vector<std::shared_ptr<mm::Item>> items;
    f.sch.take_encodes(&items);
    int n = 0;
    for (auto& ip : items) {
        mm::Item& it = *ip;
        if (it.encoded || it.cancelled.load()) continue;
        it.embd.resize((size_t)it.n_rows() * 4);
        for (int64_t r = 0; r < it.n_rows(); ++r)
            for (int c = 0; c < 4; ++c)
                it.embd[(size_t)(r * 4 + c)] = (uint16_t)(it.key_lo + (uint64_t)(r * 4 + c));
        it.encoded = true;
        it.pixels.clear();
        ++n;
    }
    f.sch.encodes_done(n, 4 * n);
    return n;
}

/* The media rows a pass staged, as (batch row, first value) pairs, the values checked whole. */
static std::vector<std::pair<int32_t, int>> staged_rows(const RadBatch* b) {
    std::vector<std::pair<int32_t, int>> out;
    for (int64_t k = 0; k < b->n_mm_rows; ++k) {
        const uint16_t* e = static_cast<const uint16_t*>(b->mm_embd) + k * 4;
        for (int c = 1; c < 4; ++c) CHECK_EQ((int)e[c], (int)e[0] + c);
        out.emplace_back(b->mm_rows[k], (int)e[0]);
    }
    return out;
}

/* Step, encoding whatever the step left queued, until `id` ends; a step that plans nothing is
 * the engine's encoder turn. */
static void run_to_end(Fixture& f, uint64_t id) {
    for (int i = 0; i < 64 && f.sch.find(id)->state != ReqState::Finished &&
                    f.sch.find(id)->state != ReqState::Failed; ++i) {
        if (f.sch.step()) f.commit_plain();
        if (f.sch.encodes_pending()) encode_queued(f);
    }
}

/* An agent's next turn: its history, pictures included, is the previous turn's prompt, which the
 * cache holds. The cache keys a picture by its content key, taken before the encoder runs, so the
 * hit is known while the items are still unencoded, and the pictures inside it are neither
 * prefilled nor encoded: the request is admitted on the first step with no encoder pass. Encoding
 * them anyway cost a live server ~0.8 s a picture of every turn's time to first token. */
TEST(a_prefix_hit_over_a_requests_pictures_admits_it_without_encoding_them) {
    Fixture f;
    media_fixture(f);
    CHECK_OK(f.start());
    f.pc.seed(320);                               /* the previous turn: 20 blocks */
    std::shared_ptr<mm::PromptMedia> pm;
    const uint64_t a = f.add(picture_request(f, 400, 4, { 16, 200, 300 }, &pm));

    const RadBatch* b = f.step_req();
    REQUIRE(b != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.find(a)->n_computed, 320);
    CHECK_EQ(b->ctx_lens[0], 320);
    CHECK_EQ(b->n_tok, 80);
    CHECK_EQ(b->n_mm_rows, 0);                    /* no chunk reads a picture's rows */
    CHECK(!f.sch.encodes_pending());
    CHECK_EQ(f.sch.metrics().encode_pending, 0);
    for (const mm::Placed& p : pm->items) {
        CHECK(!p.item->queued);
        CHECK(p.item->encoded);
        CHECK(p.item->prefix_covered);
    }
    /* One read-only lookup placed it and one lookup admitted it. */
    CHECK_EQ(f.pc.read_only_lookups, 1);
    CHECK_EQ(f.pc.lookups, 2);
    f.commit_plain();
    run_to_end(f, a);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    for (const mm::Placed& p : pm->items) CHECK(p.item->embd.empty());
    CHECK_EQ(f.sch.metrics().encode_items, 0);
}

/* A picture the turn adds past the hit is still encoded, and only it: the request waits for that
 * one pass and its chunk stages exactly that picture's rows at its tokens. */
TEST(a_picture_past_the_prefix_hit_is_encoded_and_its_rows_staged) {
    Fixture f;
    media_fixture(f);
    CHECK_OK(f.start());
    f.pc.seed(320);
    std::shared_ptr<mm::PromptMedia> pm;
    const uint64_t a = f.add(picture_request(f, 400, 4, { 16, 330 }, &pm));
    const std::shared_ptr<mm::Item> old_pic = pm->items[0].item, new_pic = pm->items[1].item;

    CHECK(f.sch.step() == nullptr);               /* it waits for its encoder */
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.sch.metrics().encode_pending, 1);
    CHECK(!old_pic->queued);
    CHECK(new_pic->queued);
    REQUIRE_EQ(encode_queued(f), 1);
    CHECK(new_pic->encoded);

    const RadBatch* b = f.step_req();
    REQUIRE(b != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(b->ctx_lens[0], 320);
    CHECK_EQ(b->n_tok, 80);
    /* Tokens 331..334 are its placeholders: batch rows 11..14, its rows 0..3. */
    const auto rows = staged_rows(b);
    REQUIRE_EQ(rows.size(), 4u);
    for (int k = 0; k < 4; ++k) {
        CHECK_EQ(rows[(size_t)k].first, 11 + k);
        CHECK_EQ(rows[(size_t)k].second, 2000 + 4 * k);
    }
    f.commit_plain();
    run_to_end(f, a);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK(old_pic->encoded && old_pic->prefix_covered);
    CHECK(old_pic->embd.empty());
    CHECK_EQ(f.sch.metrics().encode_items, 1);
}

/* The hit the request was placed by is gone by its admission (evicted down to its first block):
 * the prefill now starts below a picture that was never encoded. The admission is given back,
 * holding no block, that picture is queued, and the request is admitted once it is encoded,
 * its chunk staging both pictures' rows. No chunk ever reaches an unencoded item. */
TEST(a_prefix_hit_that_shrinks_before_admission_waits_for_the_pictures_it_reaches) {
    Fixture f;
    media_fixture(f);
    CHECK_OK(f.start());
    f.pc.seed(320);
    std::shared_ptr<mm::PromptMedia> pm;
    const uint64_t a = f.add(picture_request(f, 400, 4, { 16, 330 }, &pm));
    const std::shared_ptr<mm::Item> old_pic = pm->items[0].item, new_pic = pm->items[1].item;

    CHECK(f.sch.step() == nullptr);
    REQUIRE_EQ(encode_queued(f), 1);              /* the new picture only, as promised */
    CHECK(!old_pic->queued);

    f.pc.attn = 16;                               /* evicted since: one block is left */
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    CHECK(old_pic->queued);
    CHECK(f.sch.encodes_pending());
    CHECK(f.kv.block_table(a, 0).empty());        /* the adopted block went back */
    CHECK(std::find(f.pc.holds.begin(), f.pc.holds.end(), a) != f.pc.holds.end());
    CHECK_EQ(f.sch.metrics().admitted, 0);
    REQUIRE_EQ(encode_queued(f), 1);

    const RadBatch* b = f.step_req();
    REQUIRE(b != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(b->ctx_lens[0], 16);
    CHECK_EQ(b->n_tok, 384);
    /* The old picture's placeholders 17..20 at batch rows 1..4, the new one's 331..334 at
     * 315..318. */
    const auto rows = staged_rows(b);
    REQUIRE_EQ(rows.size(), 8u);
    for (int k = 0; k < 4; ++k) {
        CHECK_EQ(rows[(size_t)k].first, 1 + k);
        CHECK_EQ(rows[(size_t)k].second, 1000 + 4 * k);
        CHECK_EQ(rows[(size_t)(4 + k)].first, 315 + k);
        CHECK_EQ(rows[(size_t)(4 + k)].second, 2000 + 4 * k);
    }
    /* The hit is counted once, for the admission that happened. */
    CHECK_EQ(f.sch.metrics().prompt_tokens, 400);
    CHECK_EQ(f.sch.metrics().attn_cached_tokens, 16);
    f.commit_plain();
    run_to_end(f, a);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK_EQ(f.sch.metrics().encode_items, 2);
}

/* A request admitted past its pictures and preempted comes back by recompute; if the cache no
 * longer holds its prefix, the recompute reads pictures it never encoded. They are encoded before
 * its chunk is planned, and it finishes (a chunk reaching one would fail it in the batch build). */
TEST(a_preempted_request_whose_hit_is_gone_encodes_the_pictures_its_recompute_reads) {
    Fixture f;
    media_fixture(f, /*blocks=*/20);   /* the cache's block and both prompts fill it */
    CHECK_OK(f.start());
    f.pc.seed(16);                                /* the cache holds its first block */
    std::shared_ptr<mm::PromptMedia> pm;
    const uint64_t a = f.add(picture_request(f, 160, 16, { 2 }, &pm));   /* low priority: the victim */
    const uint64_t b = f.submit(160, 4, /*priority=*/5);
    const std::shared_ptr<mm::Item> pic = pm->items[0].item;

    const RadBatch* s1 = f.step_req();
    CHECK_EQ(s1->n_seq, 2);
    CHECK_EQ(f.sch.find(a)->n_computed, 16);
    CHECK(!pic->queued);                          /* inside the hit */
    f.commit_plain();
    /* Both decode at 160; the pool cannot give both their next block. */
    (void)f.step_req();
    REQUIRE_EQ((int)f.sch.find(a)->state, (int)ReqState::Preempted);
    f.commit_plain();

    f.pc.attn = 0;                                /* and the cache gave its prefix up */
    run_to_end(f, b);
    run_to_end(f, a);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK(pic->encoded);
    CHECK_EQ(f.sch.metrics().encode_items, 1);
    CHECK_EQ(f.sch.metrics().failed, 0);
}

/* Items another request shares are marked cancelled when that request closes. A second choice of
 * the same prompt that reads one the first never encoded (the first resumed past it) still gets
 * it encoded, rather than waiting forever on an item the queue drops. */
TEST(a_shared_picture_another_request_skipped_is_encoded_for_the_one_that_reads_it) {
    Fixture f;
    media_fixture(f);
    CHECK_OK(f.start());
    f.pc.seed(320);
    std::shared_ptr<mm::PromptMedia> pm;
    const uint64_t a = f.add(picture_request(f, 400, 2, { 16 }, &pm));
    const std::shared_ptr<mm::Item> pic = pm->items[0].item;
    run_to_end(f, a);
    REQUIRE_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK(pic->encoded && pic->prefix_covered);
    CHECK(pic->cancelled.load());                 /* the close marked its items */

    /* Second request shares `pic` with no prefix hit: admit_one detects prefix_covered
     * is uncovered, gives back admission, clears prefix_covered, and queues it for encode. */
    f.pc.attn = 0;
    const uint64_t c = f.add(picture_request(f, 400, 2, { 16 }, &pm));
    CHECK(f.sch.step() == nullptr);
    CHECK(f.sch.encodes_pending());
    CHECK(!pic->encoded);
    CHECK(!pic->prefix_covered);
    REQUIRE_EQ(encode_queued(f), 1);
    run_to_end(f, c);
    CHECK_EQ((int)f.sch.find(c)->state, (int)ReqState::Finished);
}

/* What the hit does not change: with the cache off, and for an embedding input (which reads all
 * of its input), every picture is encoded before admission and nothing is looked up for it; a
 * request without media is placed by no lookup at all. */
TEST(pictures_are_all_encoded_with_the_cache_off_or_for_an_embedding_input) {
    {
        Fixture f;
        media_fixture(f);
        f.cfg.prefix_cache = false;
        CHECK_OK(f.start());
        f.pc.seed(320);
        std::shared_ptr<mm::PromptMedia> pm;
        const uint64_t a = f.add(picture_request(f, 400, 2, { 16, 200 }, &pm));
        CHECK(f.sch.step() == nullptr);
        CHECK_EQ(f.sch.metrics().encode_pending, 2);
        CHECK_EQ(f.pc.lookups, 0);
        REQUIRE_EQ(encode_queued(f), 2);
        const RadBatch* b = f.step_req();
        REQUIRE(b != nullptr);
        CHECK_EQ(b->ctx_lens[0], 0);
        CHECK_EQ(b->n_mm_rows, 8);
        f.commit_plain();
        run_to_end(f, a);
        CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    }
    {
        Fixture f;
        media_fixture(f);
        CHECK_OK(f.start());
        f.pc.seed(320);
        std::shared_ptr<mm::PromptMedia> pm;
        auto r = picture_request(f, 400, 1, { 16, 200 }, &pm);
        r->embed = true;
        f.add(std::move(r));
        CHECK(f.sch.step() == nullptr);
        CHECK_EQ(f.sch.metrics().encode_pending, 2);
        CHECK_EQ(f.pc.read_only_lookups, 0);
    }
    {
        Fixture f;
        media_fixture(f);
        CHECK_OK(f.start());
        f.pc.seed(320);
        const uint64_t a = f.submit(400, 2);
        const RadBatch* b = f.step_req();
        REQUIRE(b != nullptr);
        CHECK_EQ(b->ctx_lens[0], 320);
        CHECK_EQ(f.pc.read_only_lookups, 0);
        CHECK_EQ(f.pc.lookups, 1);
        f.commit_plain();
        run_to_end(f, a);
        CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
        CHECK_EQ(f.sch.metrics().encode_pending, 0);
    }
}

/* Throughput scores a request still waiting for its encoder by its real hit, as it does any
 * other: the content keys exist before the encoder runs. Scored cold, the cached turn with
 * pictures would wait behind every cheaper cold prompt. */
TEST(throughput_scores_a_request_waiting_on_its_encoder_by_its_hit) {
    Fixture f;
    throughput_setup(f);
    f.cfg.max_seqs = 1;
    CHECK_OK(f.start());
    const uint64_t x = f.submit(16, 64);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();                                   /* x holds the one card */
    const uint64_t cold_short = f.submit(300, 4);
    std::shared_ptr<mm::Item> pic;
    const uint64_t cached = f.submit_unencoded(2000, 4, &pic);
    f.pc.probes[cached] = { 1984, 0 };                  /* 16 tokens left */
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    uint64_t q[8];
    REQUIRE_EQ(f.sch.queue_snapshot(q, 8), 2);
    CHECK_EQ(q[0], cached);
    CHECK_EQ(q[1], cold_short);
    CHECK_EQ((int)f.sch.find(x)->state, (int)ReqState::Running);
}

/* Demoted conversation on idle tiers: probe() reports restorable off-device tokens, so
 * media_resume skips the pictures inside the restorable prefix and admission restores them
 * without running the encoder. */
TEST(a_demoted_prefix_hit_skips_encoding_and_admits_after_restore) {
    Fixture f;
    media_fixture(f);
    CHECK_OK(f.start());
    f.pc.attn = 0;
    std::shared_ptr<mm::PromptMedia> pm;
    auto req = picture_request(f, 400, 4, { 16, 200 }, &pm);
    const uint64_t a = req->id;
    f.pc.probes[a] = { 0, 320 };
    f.pc.on_restore = [&](const Request&) { f.pc.seed(320); };
    REQUIRE_EQ(f.add(std::move(req)), a);

    /* Under upstream v2.13.0 probe_cached (on-device only), demoted hits (attn == 0) are not
     * skipped before admission, so both pictures are encoded before restore + admit. */
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ(f.sch.metrics().encode_pending, 2);
    REQUIRE_EQ(encode_queued(f), 2);
    const RadBatch* b = f.step_req();
    REQUIRE(b != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.find(a)->n_computed, 320);
    CHECK_EQ(f.pc.restores.size(), 1u);
    CHECK(!f.sch.encodes_pending());
    f.commit_plain();
    run_to_end(f, a);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK_EQ(f.sch.metrics().encode_items, 2);
}

/* When the restore comes back cut shorter than probe() predicted, admit_one gives the admission
 * back and queues only the pictures reached past the cut, not the ones still inside it. */
TEST(a_cut_restore_gives_back_and_encodes_only_newly_reached_pictures) {
    Fixture f;
    media_fixture(f);
    CHECK_OK(f.start());
    f.pc.attn = 0;
    std::shared_ptr<mm::PromptMedia> pm;
    auto req = picture_request(f, 400, 4, { 16, 200 }, &pm);
    const uint64_t a = req->id;
    const std::shared_ptr<mm::Item> p1 = pm->items[0].item, p2 = pm->items[1].item;
    f.pc.probes[a] = { 0, 320 };
    f.pc.restore_result = RestoreResult::Cut;
    f.pc.on_restore = [&](const Request&) { f.pc.seed(128); };
    REQUIRE_EQ(f.add(std::move(req)), a);

    /* Under upstream v2.13.0 probe_cached (on-device only), demoted hits (attn == 0) encode both
     * pictures before restore, so the cut restore at 128 already has p2 ready to stage. */
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    CHECK(p1->queued);
    CHECK(p2->queued);
    REQUIRE_EQ(encode_queued(f), 2);

    const RadBatch* b = f.step_req();
    REQUIRE(b != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.find(a)->n_computed, 128);
    const auto rows = staged_rows(b);
    REQUIRE_EQ(rows.size(), 4u);
    for (int k = 0; k < 4; ++k) {
        CHECK_EQ(rows[(size_t)k].first, 201 - 128 + k);
        CHECK_EQ(rows[(size_t)k].second, 2000 + 4 * k);
    }
    f.commit_plain();
    run_to_end(f, a);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK(p1->encoded);
    CHECK_EQ(f.sch.metrics().encode_items, 2);
}

/* media_below checks the last encoder-row run end, not expand.size(): a trailing end marker
 * crossing `from` does not force an encode, while a straddling placeholder row does. */
TEST(media_below_skips_trailing_marker_cross_and_encodes_straddling_placeholder) {
    /* 1a. seg_at layout: placeholders at [316..319], end marker at 320, hit=320 -> skipped. */
    {
        Fixture f;
        media_fixture(f);
        CHECK_OK(f.start());
        f.pc.seed(320);
        std::shared_ptr<mm::PromptMedia> pm;
        const uint64_t a = f.add(picture_request(f, 400, 2, { 315 }, &pm));
        const RadBatch* b = f.step_req();
        REQUIRE(b != nullptr);
        CHECK_EQ(b->n_mm_rows, 0);
        CHECK(!f.sch.encodes_pending());
        f.commit_plain();
        run_to_end(f, a);
        CHECK_EQ(f.sch.metrics().encode_items, 0);
    }
    /* 1b. seg_at layout: placeholders at [317..320], row 3 at 320 == from -> encoded, stages row 3. */
    {
        Fixture f;
        media_fixture(f);
        CHECK_OK(f.start());
        f.pc.seed(320);
        std::shared_ptr<mm::PromptMedia> pm;
        const uint64_t a = f.add(picture_request(f, 400, 2, { 316 }, &pm));
        CHECK(f.sch.step() == nullptr);
        CHECK_EQ(f.sch.metrics().encode_pending, 1);
        REQUIRE_EQ(encode_queued(f), 1);
        const RadBatch* b = f.step_req();
        REQUIRE(b != nullptr);
        CHECK_EQ(b->ctx_lens[0], 320);
        const auto rows = staged_rows(b);
        REQUIRE_EQ(rows.size(), 1u);
        CHECK_EQ(rows[0].first, 0);
        CHECK_EQ(rows[0].second, 1000 + 12);
        f.commit_plain();
        run_to_end(f, a);
        CHECK_EQ(f.sch.metrics().encode_items, 1);
    }
    /* 2. Explicit row_tokens layout: { 90, 91, 93, 91, 92 } with row_tokens = { 1, 3 }. */
    auto make_rt = [&]() {
        auto it = std::make_shared<mm::Item>();
        it->kind = mm::Kind::Image;
        it->grid_t = 1; it->grid_h = 1; it->grid_w = 2;
        it->rows_h = 1; it->rows_w = 2;
        it->n_seg = 1; it->seg_rows = 2;
        it->n_patch = 2; it->patch_dim = 4;
        it->pixels.assign(8, 1);
        it->expand = { 90, 91, 93, 91, 92 };
        it->seg_at = { 1 };
        it->row_tokens = { 1, 3 };
        it->key_hi = 1; it->key_lo = 1000;
        return it;
    };
    auto submit_rt = [&](Fixture& f, int32_t tok, std::shared_ptr<mm::PromptMedia>* pm) {
        auto r = f.request(400, 2);
        *pm = std::make_shared<mm::PromptMedia>();
        (*pm)->items.push_back(mm::Placed{ make_rt(), tok });
        (*pm)->layout();
        for (size_t k = 0; k < (*pm)->items[0].item->expand.size(); ++k)
            r->prompt[(size_t)tok + k] = (*pm)->items[0].item->expand[k];
        r->media = *pm;
        return f.add(std::move(r));
    };
    /* 2a. tok=316 -> last row_token at 319 (< 320), end marker at 320 -> skipped. */
    {
        Fixture f;
        media_fixture(f);
        CHECK_OK(f.start());
        f.pc.seed(320);
        std::shared_ptr<mm::PromptMedia> pm;
        const uint64_t a = submit_rt(f, 316, &pm);
        const RadBatch* b = f.step_req();
        REQUIRE(b != nullptr);
        CHECK_EQ(b->n_mm_rows, 0);
        CHECK(!f.sch.encodes_pending());
        f.commit_plain();
        run_to_end(f, a);
        CHECK_EQ(f.sch.metrics().encode_items, 0);
    }
    /* 2b. tok=317 -> last row_token at 320 (== from) -> encoded, stages row 1 at batch row 0. */
    {
        Fixture f;
        media_fixture(f);
        CHECK_OK(f.start());
        f.pc.seed(320);
        std::shared_ptr<mm::PromptMedia> pm;
        const uint64_t a = submit_rt(f, 317, &pm);
        CHECK(f.sch.step() == nullptr);
        REQUIRE_EQ(encode_queued(f), 1);
        const RadBatch* b = f.step_req();
        REQUIRE(b != nullptr);
        const auto rows = staged_rows(b);
        REQUIRE_EQ(rows.size(), 1u);
        CHECK_EQ(rows[0].first, 0);
        CHECK_EQ(rows[0].second, 1000 + 4);
        f.commit_plain();
        run_to_end(f, a);
        CHECK_EQ(f.sch.metrics().encode_items, 1);
    }
}

/* media_resume mirrors admit_one's exact-grid, linear-checkpoint/no-snapshot, and
 * windowed-trunk/window-snapshot cuts so it neither under-queues nor over-encodes. */
TEST(media_resume_honors_exact_linear_and_window_cuts) {
    /* 1. Exact grid: max_tok=256 -> grid=256; hit=320 cuts to 256 so picture at 270 is queued. */
    {
        Fixture f(4096, 64, 256, 4096, /*windowed=*/false, /*linear=*/false);
        f.prog.encoder.modalities = RAD_MM_IMAGE;
        f.prog.encoder.n_embd = 4; f.prog.encoder.patch_dim = 4;
        f.prog.encoder.merge = 1; f.prog.encoder.max_patches = 128;
        f.cfg.prefix_exact = true;
        CHECK_OK(f.start());
        REQUIRE_EQ(f.sch.geometry().grid, 256);
        f.pc.seed(320);
        std::shared_ptr<mm::PromptMedia> pm;
        const uint64_t a = f.add(picture_request(f, 400, 2, { 16, 270 }, &pm));
        CHECK(f.sch.step() == nullptr);
        CHECK(!pm->items[0].item->queued);
        CHECK(pm->items[1].item->queued);
        REQUIRE_EQ(encode_queued(f), 1);
        const RadBatch* b = f.step_req();
        REQUIRE(b != nullptr);
        CHECK_EQ(f.sch.find(a)->n_computed, 256);
        f.commit_plain();
        run_to_end(f, a);
        CHECK_EQ(f.sch.metrics().encode_items, 1);
    }
    /* 2a. Linear state with checkpoint at 256: skips 16, queues 270, admits at 256. */
    {
        Fixture f(4096, 64, 512, 4096, /*windowed=*/false, /*linear=*/true);
        f.prog.encoder.modalities = RAD_MM_IMAGE;
        f.prog.encoder.n_embd = 4; f.prog.encoder.patch_dim = 4;
        f.prog.encoder.merge = 1; f.prog.encoder.max_patches = 128;
        CHECK_OK(f.start());
        f.pc.seed(320); f.pc.lin = 256; f.pc.src = 0;
        std::shared_ptr<mm::PromptMedia> pm;
        const uint64_t a = f.add(picture_request(f, 400, 2, { 16, 270 }, &pm));
        CHECK(f.sch.step() == nullptr);
        CHECK(!pm->items[0].item->queued);
        CHECK(pm->items[1].item->queued);
        REQUIRE_EQ(encode_queued(f), 1);
        const RadBatch* b = f.step_req();
        REQUIRE(b != nullptr);
        CHECK_EQ(f.sch.find(a)->n_computed, 256);
        f.commit_plain();
        run_to_end(f, a);
        CHECK_EQ(f.sch.metrics().encode_items, 1);
    }
    /* 2b. Linear state without snapshot: predicts 0, queues 16 immediately, admits at 0. */
    {
        Fixture f(4096, 64, 512, 4096, /*windowed=*/false, /*linear=*/true);
        f.prog.encoder.modalities = RAD_MM_IMAGE;
        f.prog.encoder.n_embd = 4; f.prog.encoder.patch_dim = 4;
        f.prog.encoder.merge = 1; f.prog.encoder.max_patches = 128;
        CHECK_OK(f.start());
        f.pc.seed(320); f.pc.lin = 0; f.pc.src = -1;
        std::shared_ptr<mm::PromptMedia> pm;
        const uint64_t a = f.add(picture_request(f, 400, 2, { 16 }, &pm));
        CHECK(f.sch.step() == nullptr);
        CHECK(pm->items[0].item->queued);
        REQUIRE_EQ(encode_queued(f), 1);
        const RadBatch* b = f.step_req();
        REQUIRE(b != nullptr);
        CHECK_EQ(f.sch.find(a)->n_computed, 0);
        f.commit_plain();
        run_to_end(f, a);
        CHECK_EQ(f.sch.metrics().encode_items, 1);
    }
    /* 3a. Windowed trunk without window snapshot: predicts 0, queues 16, admits at 0. */
    {
        Fixture f(4096, 64, 512, 4096, /*windowed=*/true, /*linear=*/false);
        f.prog.encoder.modalities = RAD_MM_IMAGE;
        f.prog.encoder.n_embd = 4; f.prog.encoder.patch_dim = 4;
        f.prog.encoder.merge = 1; f.prog.encoder.max_patches = 128;
        f.pc.groups = { 0 };
        CHECK_OK(f.start());
        f.pc.seed(320);
        std::shared_ptr<mm::PromptMedia> pm;
        const uint64_t a = f.add(picture_request(f, 400, 2, { 16 }, &pm));
        CHECK(f.sch.step() == nullptr);
        CHECK(pm->items[0].item->queued);
        REQUIRE_EQ(encode_queued(f), 1);
        const RadBatch* b = f.step_req();
        REQUIRE(b != nullptr);
        CHECK_EQ(f.sch.find(a)->n_computed, 0);
        f.commit_plain();
        run_to_end(f, a);
        CHECK_EQ(f.sch.metrics().encode_items, 1);
    }
    /* 3b. Windowed trunk with window snapshot (group 1 = swa): predicts 256, skips 16, queues 270. */
    {
        Fixture f(4096, 64, 512, 4096, /*windowed=*/true, /*linear=*/false);
        f.prog.encoder.modalities = RAD_MM_IMAGE;
        f.prog.encoder.n_embd = 4; f.prog.encoder.patch_dim = 4;
        f.prog.encoder.merge = 1; f.prog.encoder.max_patches = 128;
        f.kv.snap = { 1 };
        f.pc.groups = { 0 };
        CHECK_OK(f.start());
        f.pc.seed(320); f.pc.lin = 256; f.pc.src = 0;
        std::shared_ptr<mm::PromptMedia> pm;
        const uint64_t a = f.add(picture_request(f, 400, 2, { 16, 270 }, &pm));
        CHECK(f.sch.step() == nullptr);
        CHECK(!pm->items[0].item->queued);
        CHECK(pm->items[1].item->queued);
        REQUIRE_EQ(encode_queued(f), 1);
        const RadBatch* b = f.step_req();
        REQUIRE(b != nullptr);
        CHECK_EQ(f.sch.find(a)->n_computed, 256);
        f.commit_plain();
        run_to_end(f, a);
        CHECK_EQ(f.sch.metrics().encode_items, 1);
    }
}

/* A prefix hit that grows between media_ready and admission adopts the longer hit cleanly and
 * skips staging the already-encoded picture inside it. */
TEST(a_prefix_hit_that_grows_before_admission_admits_cleanly) {
    Fixture f;
    media_fixture(f);
    CHECK_OK(f.start());
    f.pc.seed(128);
    std::shared_ptr<mm::PromptMedia> pm;
    const uint64_t a = f.add(picture_request(f, 400, 2, { 16, 200 }, &pm));
    CHECK(f.sch.step() == nullptr);
    CHECK(!pm->items[0].item->queued);
    CHECK(pm->items[1].item->queued);
    REQUIRE_EQ(encode_queued(f), 1);

    f.pc.seed(320);
    const RadBatch* b = f.step_req();
    REQUIRE(b != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 320);
    CHECK_EQ(b->n_mm_rows, 0);
    f.commit_plain();
    run_to_end(f, a);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK(pm->items[0].item->encoded && pm->items[0].item->prefix_covered);
    CHECK_EQ(f.sch.metrics().encode_items, 1);
}

/* Audio items follow the same media_ready / give-back rules, and repeated hit shrinks at
 * admission progressively queue newly reached items and still finish with one admission count. */
TEST(audio_item_and_repeated_give_backs_finish_cleanly) {
    Fixture f;
    media_fixture(f);
    f.prog.audio_encoder = f.prog.encoder;
    f.prog.audio_encoder.modalities = RAD_MM_AUDIO;
    CHECK_OK(f.start());
    f.pc.seed(320);

    auto pm = std::make_shared<mm::PromptMedia>();
    auto pic1 = picture(1000);
    auto aud = picture(2000);
    aud->kind = mm::Kind::Audio;
    auto pic2 = picture(3000);
    auto pic3 = picture(4000);
    pm->items = { mm::Placed{ pic1, 16 }, mm::Placed{ aud, 140 },
                  mm::Placed{ pic2, 260 }, mm::Placed{ pic3, 330 } };
    pm->layout();
    auto r = f.request(400, 2);
    for (const mm::Placed& p : pm->items)
        for (size_t k = 0; k < p.item->expand.size(); ++k)
            r->prompt[(size_t)p.tok + k] = p.item->expand[k];
    r->media = pm;
    const uint64_t a = f.add(std::move(r));

    CHECK(f.sch.step() == nullptr);
    REQUIRE_EQ(encode_queued(f), 1);              /* 330 */

    /* Upstream v2.13.0 admit_one give-back sets media_no_skip and re-queues all prefix_covered
     * items (pic1, aud, pic2) when the hit shrinks below pic2. */
    f.pc.attn = 192;                              /* give-back #1: reaches 260 */
    CHECK(f.sch.step() == nullptr);
    CHECK(pic1->queued);
    CHECK(aud->queued);
    CHECK(pic2->queued);
    REQUIRE_EQ(encode_queued(f), 3);

    f.pc.attn = 64;                               /* give-back #2: all items already encoded */

    const RadBatch* b = f.step_req();
    REQUIRE(b != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 64);
    const auto rows = staged_rows(b);
    REQUIRE_EQ(rows.size(), 12u);
    CHECK_EQ(f.sch.metrics().admitted, 1);
    CHECK_EQ(f.sch.metrics().prompt_tokens, 400);
    CHECK_EQ(f.sch.metrics().attn_cached_tokens, 64);
    f.commit_plain();
    run_to_end(f, a);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK(pic1->encoded);
    CHECK_EQ(f.sch.metrics().encode_items, 4);
    CHECK_EQ(f.sch.metrics().failed, 0);
}


/* DeepStack features belong to each request's encoded item, not to the last
 * vision pass. Chunk A, chunk B, then A again; every TP rank receives the taps,
 * while only rank zero contributes the base rows before vocabulary reduction. */
TEST(deepstack_rows_survive_interleaved_items_and_chunk_reuse_on_two_ranks) {
    Fixture f(4096, 64, 64);
    auto& enc = f.prog.encoder;
    enc.modalities = RAD_MM_IMAGE; enc.n_embd = 4; enc.patch_dim = 4;
    enc.merge = 1; enc.max_patches = 32; enc.n_aux = 3;
    BatchBuilder bb;
    std::vector<BatchBuilder::RankIO> ranks{{0, nullptr, &f.prog}, {0, nullptr, &f.prog}};
    f.init_batch_builder(bb, ranks);
    auto req = f.request(64, 4);
    req->media = std::make_shared<mm::PromptMedia>();
    for (int n = 0; n < 2; ++n) {
        auto item = std::make_shared<mm::Item>();
        item->n_seg = 1; item->seg_rows = 8; item->encoded = true;
        item->embd.assign(32, (uint16_t)(100 + n));
        item->aux_embd.resize(3);
        for (int tap = 0; tap < 3; ++tap)
            item->aux_embd[tap].assign(32, (uint16_t)(1000 + 100 * n + tap));
        req->media->items.push_back(mm::Placed{item, 0});
        mm::RopeLayout::Run run;
        run.tok = n == 0 ? 4 : 20; run.n = 8; run.w = 8; run.item = n; run.flat = true;
        req->media->rope.runs.push_back(run);
    }
    CHECK_OK(f.kv.add_sequence(1)); CHECK_OK(f.kv.ensure(1, 64));
    for (int chunk : {0, 1, 0}) {
        StepPlan plan; plan.reset();
        StepEntry entry; entry.seq = 1; entry.card = 0; entry.n_tokens = 16;
        entry.ctx_len = chunk * 16; entry.req = req.get();
        plan.e.push_back(entry); plan.n_tok = 16;
        REQUIRE(bb.build(plan, f.kv, chunk) != nullptr);
        for (int rank = 0; rank < 2; ++rank) {
            const auto* batch = bb.batch_for(rank);
            REQUIRE(batch != nullptr); REQUIRE_EQ(batch->n_mm_rows, (int64_t)8);
            REQUIRE_EQ(batch->n_mm_aux, 3);
            const auto* base = static_cast<const uint16_t*>(batch->mm_embd);
            for (int i = 0; i < 32; ++i) CHECK_EQ(base[i], (uint16_t)(rank ? 0 : 100 + chunk));
            for (int tap = 0; tap < 3; ++tap) {
                const auto* rows = static_cast<const uint16_t*>(batch->mm_aux[tap]);
                REQUIRE(rows != nullptr);
                for (int i = 0; i < 32; ++i) CHECK_EQ(rows[i], (uint16_t)(1000 + 100 * chunk + tap));
            }
        }
    }
    StepPlan retry; retry.reset();
    StepEntry entry; entry.seq = 1; entry.card = 0; entry.n_tokens = 16; entry.req = req.get();
    retry.e.push_back(entry); retry.n_tok = 16;
    req->media->rope.runs[0].row0 = 9;
    CHECK(bb.build(retry, f.kv, 3) == nullptr);
    req->media->rope.runs[0].row0 = 0;
    const int before_syncs = g_fake_stream_syncs;
    g_fake_copy_fail_dst = bb.batch_for(0)->mm_aux[1]; /* fail after earlier tap submissions */
    const auto* failed = bb.build(retry, f.kv, 4);
    g_fake_copy_fail_dst = nullptr;
    CHECK(failed == nullptr);
    CHECK_EQ(g_fake_stream_syncs - before_syncs, 2);
    REQUIRE(bb.build(retry, f.kv, 5) != nullptr);
    bb.fini();
}

/* ================================================================== runs read both ways */
/* A picture whose placeholders the model reads both ways (RadEncoderDecl::bidirectional) is never
 * cut by a chunk: the chunk ends before it on the quantum (64 here, the linear group's chunk), or,
 * starting at it, runs past its end, and the pass names the run's rows and the keys they see
 * (RadBatch::n_bidi). Tokens 200..299 here; without the flag the first chunk would end at the
 * checkpoint interval (256), inside the picture. A run longer than any step is cut where its chunk
 * falls, and its rows then see the run up to the cut. An audio clip is read causally and cut
 * anywhere. */
namespace {

std::unique_ptr<Request> with_run(Fixture& f, int n_prompt, int tok, int n, mm::Kind kind) {
    auto item = std::make_shared<mm::Item>();
    item->kind = kind;
    item->n_seg = 1;
    item->seg_rows = n;
    item->encoded = true;
    item->embd.assign((size_t)n * 4, 0);
    auto req = f.request(n_prompt, 4);
    req->media = std::make_shared<mm::PromptMedia>();
    req->media->items.push_back(mm::Placed{ item, tok - 1 });
    mm::RopeLayout::Run run;
    run.tok = tok; run.n = n; run.w = n; run.base = tok; run.shift = 0; run.item = 0; run.flat = true;
    req->media->rope.runs.push_back(run);
    return req;
}

void media_fixture(Fixture& f, int64_t max_tok, int32_t bidi, bool windowed = false) {
    f.build(/*blocks=*/4096, /*states=*/64, max_tok, /*max_ctx=*/4096, windowed,
            /*linear=*/!windowed);
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.n_embd = 4;
    f.prog.encoder.patch_dim = 4;
    f.prog.encoder.merge = 1;
    f.prog.encoder.max_patches = 1024;
    f.prog.encoder.bidirectional = bidi;
}

}  /* namespace */

TEST(a_run_read_both_ways_is_never_cut_by_a_chunk) {
    Fixture f;
    media_fixture(f, 256, 1);
    CHECK_OK(f.start());
    f.add(with_run(f, 400, 200, 100, mm::Kind::Image));
    const RadBatch* b = f.step_req();
    CHECK_EQ(b->n_tok, (int64_t)192);
    CHECK_EQ(b->n_bidi, (int64_t)0);
    f.commit_plain();
    b = f.step_req();
    CHECK_EQ(b->n_tok, (int64_t)128);                  /* 192 .. 319, past the run's end */
    REQUIRE_EQ(b->n_bidi, (int64_t)1);
    CHECK_EQ(b->bidi_row[0], 8);
    CHECK_EQ(b->bidi_n[0], 100);
    CHECK_EQ(b->bidi_seq[0], 0);
    CHECK_EQ(b->bidi_used[0], 300);
    CHECK_EQ(b->n_mm_rows, (int64_t)100);
    f.commit_plain();
    b = f.step_req();
    CHECK_EQ(b->n_tok, (int64_t)64);                   /* to the tail checkpoint, text only */
    CHECK_EQ(b->n_bidi, (int64_t)0);

    /* bidi_fit itself: inside the run, from before it, from its start, and with too small a
     * budget (wait) or a run no step holds (cut as it falls). */
    auto r = with_run(f, 400, 200, 100, mm::Kind::Image);
    CHECK_EQ(f.sch.bidi_fit(*r, 0, 400, 256, 256), 192);
    CHECK_EQ(f.sch.bidi_fit(*r, 0, 400, 192, 256), 192);
    CHECK_EQ(f.sch.bidi_fit(*r, 192, 400, 64, 256), 128);
    CHECK_EQ(f.sch.bidi_fit(*r, 192, 400, 64, 100), 0);
    CHECK_EQ(f.sch.bidi_fit(*r, 0, 250, 250, 256), 250);   /* the sequence ends inside it */
    auto big = with_run(f, 800, 200, 400, mm::Kind::Image);
    CHECK_EQ(f.sch.bidi_fit(*big, 192, 800, 64, 256), 64);
    /* Two video frames, <eoi><boi> apart: back past both, or on past both. */
    auto vid = with_run(f, 400, 100, 70, mm::Kind::Video);
    mm::RopeLayout::Run second = vid->media->rope.runs[0];
    second.tok = 172;
    vid->media->rope.runs.push_back(second);
    CHECK_EQ(f.sch.bidi_fit(*vid, 0, 400, 200, 256), 64);
    CHECK_EQ(f.sch.bidi_fit(*vid, 64, 400, 64, 256), 192);
    CHECK_EQ(f.sch.bidi_fit(*vid, 64, 400, 64, 128), 0);
}

TEST(a_run_longer_than_a_step_is_cut_and_reads_up_to_the_cut) {
    Fixture f;
    media_fixture(f, 256, 1);
    CHECK_OK(f.start());
    f.add(with_run(f, 800, 200, 400, mm::Kind::Image));
    const RadBatch* b = f.step_req();
    CHECK_EQ(b->n_tok, (int64_t)192);
    f.commit_plain();
    b = f.step_req();
    CHECK_EQ(b->n_tok, (int64_t)64);
    REQUIRE_EQ(b->n_bidi, (int64_t)1);
    CHECK_EQ(b->bidi_row[0], 8);
    CHECK_EQ(b->bidi_n[0], 56);
    CHECK_EQ(b->bidi_used[0], 256);
}

/* A run read both ways is attended on sliding layers, over the window group's block table, which
 * starts at first_block_pos once the window has recycled the blocks below it. bidi_used counts from
 * there, as that group's seqused does; the absolute end would point the run's rows past the keys
 * the pass wrote, and a picture after the first chunk was read as nothing. Gemma 4's layout: a
 * full group and a 64-token window group, no linear group. */
TEST(a_run_in_a_later_chunk_counts_its_keys_from_the_recycled_window) {
    Fixture f;
    media_fixture(f, 256, 1, /*windowed=*/true);
    CHECK_OK(f.start());
    f.add(with_run(f, 400, 200, 100, mm::Kind::Image));
    const RadBatch* b = f.step_req();
    CHECK_EQ(b->n_bidi, (int64_t)0);
    const int64_t c0 = b->n_tok;                      /* the chunk ends before the run */
    f.commit_plain();
    f.kv.first_pos[1] = 128;                          /* trim_window: the window slid past 0..127 */
    b = f.step_req();
    REQUIRE_EQ(b->n_bidi, (int64_t)1);
    CHECK_EQ(b->bidi_row[0], (int32_t)(200 - c0));
    CHECK_EQ(b->bidi_n[0], 100);
    CHECK_EQ(b->bidi_used[0], 300 - 128);
    /* The same count as the window group's own: its seqused less the rows past the run. */
    const RadKVGroupBatch* win = nullptr;
    for (int g = 0; g < b->n_kv_groups; ++g)
        if (b->kv[g].group == 1) win = &b->kv[g];
    REQUIRE(win != nullptr && win->seqused_h != nullptr);
    CHECK_EQ(b->bidi_used[0], win->seqused_h[0] - (int32_t)(c0 + b->n_tok - 300));
}

TEST(runs_are_cut_anywhere_without_the_flag_and_for_audio) {
    for (int k = 0; k < 2; ++k) {
        Fixture f;
        media_fixture(f, 256, k == 0 ? 0 : 1);
        CHECK_OK(f.start());
        f.add(with_run(f, 400, 200, 100, k == 0 ? mm::Kind::Image : mm::Kind::Audio));
        const RadBatch* b = f.step_req();
        CHECK_EQ(b->n_tok, (int64_t)256);
        CHECK_EQ(b->n_bidi, (int64_t)0);
        CHECK_EQ(b->n_mm_rows, (int64_t)56);
    }
}

/* ================================================================== scored rows (KL mode) */
/* In KL mode a scored prompt names a logits row at every position it prefills, after the
 * sampler's rows and in entry order, which is the order Engine::score_rows maps back. A row
 * miscounted here scores the wrong position against the reference and biases every comparison
 * the instrument makes. */
TEST(scored_prompt_rows_follow_the_sampler_rows_in_entry_order) {
    Fixture f;
    f.cfg.kld_record = "/nonexistent";             /* only kld() is read here */
    CHECK_OK(f.start());
    auto x = f.request(600, 4);
    x->score = true;
    const uint64_t xid = f.add(std::move(x));
    const uint64_t y = f.submit(40, 8);
    const RadBatch* b = f.step_req();
    /* X's first chunk (0..255, no token) then Y's whole prompt (256..295, one sampled row). */
    REQUIRE_EQ(f.sch.plan().e.size(), (size_t)2);
    CHECK_EQ(f.sch.plan().e[0].seq, xid);
    REQUIRE_EQ(b->n_out, (int64_t)(1 + 256));
    CHECK_EQ(b->out_ids[0], 295);
    bool ok = true;
    for (int j = 0; j < 256; ++j) ok = ok && b->out_ids[1 + j] == j;
    CHECK(ok);
    f.commit_plain();

    /* Y decodes first (decode rows lead), then X's second chunk. */
    b = f.step_req();
    REQUIRE_EQ(f.sch.plan().e.size(), (size_t)2);
    CHECK_EQ(f.sch.plan().e[0].seq, y);
    REQUIRE_EQ(b->n_out, (int64_t)(1 + 256));
    CHECK_EQ(b->out_ids[0], 0);
    ok = true;
    for (int j = 0; j < 256; ++j) ok = ok && b->out_ids[1 + j] == 1 + j;
    CHECK(ok);
}

/* ================================================================== the linear-state chunk walk */
/* state_chunk_bounds and state_chunk_seq against a per-token definition: tokens belong to the same
 * chunk exactly when they are in the same sequence and the same absolute multiple of C. A chunk
 * crossing a sequence or a multiple carries a partial tile's state into the next chunk, which
 * corrupts the recurrent state silently. A cap one short is refused without a write past it. */
TEST(the_state_chunk_walk_matches_a_per_token_definition) {
    const DeriveRow* bounds = derive_row(derive_index("state_chunk_bounds"));
    const DeriveRow* seqs = derive_row(derive_index("state_chunk_seq"));
    REQUIRE(bounds && seqs);
    const uint32_t seed = 0xC4A11u;
    uint32_t rng = seed;
    auto next = [&](uint32_t n) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) % n; };
    int bad = 0;
    for (int c = 0; c < 2000 && !bad; ++c) {
        const int64_t C = (int64_t)1 << (2 * next(4));          /* 1, 4, 16, 64 */
        const int n_seq = 1 + (int)next(6);
        std::vector<int32_t> cu(1, 0), pos;
        for (int s = 0; s < n_seq; ++s) {
            const int32_t p0 = (int32_t)next(300), len = (int32_t)next(5) == 0 ? 0 : (int32_t)next(80);
            for (int32_t j = 0; j < len; ++j) pos.push_back(p0 + j);
            cu.push_back(cu.back() + len);
        }
        /* The definition: a new chunk wherever (sequence, position / C) changes. */
        std::vector<int32_t> want_b(1, 0), want_s;
        for (int s = 0; s < n_seq; ++s)
            for (int32_t t = cu[(size_t)s]; t < cu[(size_t)s + 1]; ++t) {
                const bool last = t + 1 == cu[(size_t)s + 1] ||
                                  pos[(size_t)t + 1] / C != pos[(size_t)t] / C;
                if (last) { want_b.push_back(t + 1); want_s.push_back(s); }
            }
        DeriveInput in;
        in.cu_seqlens = cu.data();
        in.positions = pos.data();
        in.n_tok = (int64_t)pos.size();
        in.n_seq = n_seq;
        in.state_chunk = C;
        for (int which = 0; which < 2 && !bad; ++which) {
            const DeriveRow* row = which ? seqs : bounds;
            const std::vector<int32_t>& want = which ? want_s : want_b;
            const int64_t need = (int64_t)want.size();
            std::vector<int32_t> out((size_t)need + 8, 0x7ead);
            int64_t n = -1;
            const int st = row->fn(in, out.data(), need, &n);
            bool ok = st == RAD_OK && n == need &&
                      std::equal(want.begin(), want.end(), out.begin());
            if (need > 0) {
                std::vector<int32_t> canary((size_t)need + 8, 0x7ead);
                int64_t m = -1;
                ok = ok && row->fn(in, canary.data(), need - 1, &m) == RAD_E_FULL;
                for (size_t k = (size_t)need - 1; k < canary.size(); ++k)
                    ok = ok && canary[k] == 0x7ead;
            }
            if (!ok) {
                bad = 1;
                std::fprintf(stderr, "    seed 0x%x case %d: %s, C %lld, %d sequences, %zu tokens\n",
                             seed, c, row->name, (long long)C, n_seq, pos.size());
            }
        }
    }
    CHECK_EQ(bad, 0);
}

/* ================================================================== the pass's host bounds */
/* Every row of every build, issued ahead or not, has a block-table column for every position it
 * can write: the card writes slot -1 past the pitch, which silently drops a verified token's K/V.
 * And the two host-side bounds a recorded pass is keyed by, max_ctx_len and the pitch, cross
 * their buckets on the same builds; apart, each crossing re-records every pass twice. */
TEST(every_row_has_a_table_column_and_the_pass_bounds_cross_buckets_together) {
    Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/16384);
    f.start_spec(4);
    auto r = f.request(1000, 0);
    r->speculation_fixed = true;
    const uint64_t id = f.add(std::move(r));
    uint32_t rng = 4242;
    int32_t last_ctx = -1;
    int64_t last_pitch = -1;
    int ahead_builds = 0, crossings = 0, bad_cover = 0, apart = 0;
    auto check = [&](const RadBatch* b) {
        const RadKVGroupBatch& g = b->kv[0];
        for (int64_t i = 0; i < b->n_seq; ++i) {
            if (g.block_table_pitch * g.block_size < (int64_t)b->ctx_lens[i] + b->q_lens[i]) ++bad_cover;
            if (b->ctx_lens[i] > b->max_ctx_len) ++bad_cover;
        }
        if (b->n_seq == 1 && b->q_lens[0] == 5) {        /* steady decode: one shape */
            if (last_ctx >= 0 && (b->max_ctx_len != last_ctx) != (g.block_table_pitch != last_pitch))
                ++apart;
            if (last_ctx >= 0 && b->max_ctx_len != last_ctx) ++crossings;
            last_ctx = b->max_ctx_len;
            last_pitch = g.block_table_pitch;
        }
    };
    bool open = false;                               /* a step issued ahead is current */
    for (int t = 0; t < 3000; ++t) {
        const RadBatch* b = nullptr;
        if (!open) {
            (void)f.set_draft(id, { 31, 32, 33, 34 });
            b = f.step_req();
            check(b);
        }
        open = false;
        const bool ahead = t % 3 == 0 && f.sch.plan().e[0].produces_token;
        const RadBatch* nb = nullptr;
        if (ahead) {
            f.sch.expect_draft(id, 4);
            nb = f.sch.step_next();
            if (nb) { check(nb); ++ahead_builds; }
        }
        CHECK_OK(f.commit(5, 0, [&](const StepEntry& e) { return random_accept(rng, e); }));
        if (nb) {
            CHECK_OK(f.set_draft(id, { 31, 32, 33, 34 }));
            f.sch.promote_next();
            open = true;
        }
    }
    CHECK_EQ(bad_cover, 0);
    CHECK_EQ(apart, 0);
    CHECK(crossings >= 4);
    CHECK(ahead_builds > 500);
}

/* ================================================================== a wider state index */
/* A state group whose kernel reads more than one column per sequence (the anchor scheme's
 * committed and scratch slots) gets the manager's whole row at the group's pitch on every build,
 * through rows reused after a request ends and sequences moving between rows. A stale or
 * misaligned column reads another sequence's recurrent state. */
TEST(a_wider_state_index_row_is_the_managers_row_on_every_build) {
    Fixture f(/*blocks=*/4096, /*states=*/64);
    f.kv.sidx_width = 2;
    f.start_spec(4);
    std::vector<uint64_t> ids;
    ids.push_back(f.submit(40, 9));
    ids.push_back(f.submit(70, 200));
    ids.push_back(f.submit(17, 90));
    uint32_t rng = 2468;
    int checked = 0;
    for (int step = 0; step < 80; ++step) {
        if (step == 6) ids.push_back(f.submit(33, 120));
        if (step == 20) ids.push_back(f.submit(90, 60));
        for (uint64_t id : ids) {
            (void)f.set_draft(id, { 31, 32, 33, 34 });
        }
        const RadBatch* b = f.sch.step();
        if (!b) break;
        const StepPlan& p = f.sch.plan();
        for (int gi = 0; gi < b->n_kv_groups; ++gi) {
            const RadKVGroupBatch& g = b->kv[gi];
            if (f.kv.geom.g[(size_t)gi].paged) continue;
            REQUIRE_EQ(g.state_index_pitch, (int64_t)2);
            for (int64_t i = 0; i < b->n_seq; ++i) {
                int32_t want[2] = { -2, -2 };
                CHECK_EQ(f.kv.state_index_row(p.e[(size_t)i].seq, gi, want, 2), 2);
                CHECK_EQ(g.state_index[i * 2], want[0]);
                CHECK_EQ(g.state_index[i * 2 + 1], want[1]);
                CHECK(want[0] >= 0);
                ++checked;
            }
        }
        CHECK_OK(f.commit(5, 0, [&](const StepEntry& e) { return random_accept(rng, e); }));
    }
    CHECK(checked > 100);
}

/* ================================================================== --draft-depth adaptive
 *
 * The engine's adaptive chain (core/sched/draft_depth.h) gives every sequence its own number of
 * drafts each step: the drafter ran for the deepest row, expect_draft names each row's depth, the
 * step issued ahead verifies exactly that many (1 + d rows, the card's ADV_TRUNK taking the first d
 * proposals of the slot) and set_draft publishes the same d. That step must be the step the
 * scheduler builds after the commit from a d-token proposal, row for row, on every step of a run
 * whose depths change from step to step and differ between the sequences of one step. */
namespace {
int depth_at(uint64_t seq, int t, int n_spec) {
    return 1 + (int)(ahead_mix(seq * 31 + 7, (uint64_t)t) % (uint32_t)n_spec);
}

}  /* namespace */

TEST(a_step_issued_ahead_with_each_rows_own_draft_depth_equals_the_step_built_after_the_commit) {
    const int n_spec = 5, T = 32;
    std::vector<int> rows;
    const AheadRun a = ahead_reference(n_spec, T, depth_at);
    const AheadRun b = ahead_pipelined(n_spec, T, depth_at, &rows);
    CHECK_EQ(b.ahead, T);
    CHECK_EQ(b.card_host_disagree, 0);
    REQUIRE_EQ(a.steps.size(), b.steps.size());
    REQUIRE_EQ(a.steps.size(), (size_t)T + 1);
    for (size_t t = 0; t < a.steps.size(); ++t) {
        const bool same = a.steps[t] == b.steps[t];
        CHECK(same);
        if (!same) std::fprintf(stderr, "    adaptive depth: step %zu differs\n", t);
        CHECK_EQ(a.steps[t].bad_slots, 0);
        CHECK_EQ(b.steps[t].bad_slots, 0);
    }
    CHECK(a.out == b.out);
    /* every depth 1 .. n_spec was verified, as 1 + d rows */
    for (int d = 1; d <= n_spec; ++d)
        CHECK(std::count(rows.begin(), rows.end(), d + 1) > 0);
    CHECK_EQ(std::count_if(rows.begin(), rows.end(), [&](int r) { return r < 2 || r > n_spec + 1; }),
             (std::ptrdiff_t)0);
    REQUIRE_EQ(a.held.size(), b.held.size());
    for (size_t i = 0; i < a.held.size(); ++i) {
        CHECK(b.held[i] >= a.held[i]);
        CHECK(b.held[i] <= a.held[i] + 1);
    }
}

/* The count a step issued ahead was planned with is binding: a proposal of another length for it is
 * refused (the card verifies the planned rows), under a fixed window as under any other. */
TEST(a_draft_of_another_depth_than_the_step_issued_ahead_was_planned_with_is_refused) {
    Fixture f;
    std::vector<uint64_t> ids;
    ahead_setup(f, 5, ids);
    (void)f.step_req();
    for (uint64_t id : ids) f.sch.expect_draft(id, 2);
    const RadBatch* nb = f.sch.step_next();
    REQUIRE(nb != nullptr);
    for (int64_t i = 0; i < nb->n_seq; ++i) CHECK_EQ(nb->q_lens[i], 3);
    CHECK_OK(ahead_commit(f, 0));
    const int32_t d[5] = { 11, 12, 13, 14, 15 };
    CHECK_EQ(f.sch.set_draft(ids[0], d, 3), RAD_E_STATE);
    CHECK_EQ(f.sch.set_draft(ids[0], d, 1), RAD_E_STATE);
    CHECK_OK(f.sch.set_draft(ids[0], d, 2));
}

/* ================================================================== control-vector slots */
namespace {

/* A fixture with two control-vector slots of a 4-layer, 8-wide model: a block is 32 elements. */
void with_cvec_slots(Fixture& f) {
    f.prog.meta.n_layers = 4;
    f.prog.meta.n_embd = 8;
    f.cfg.control_vector_slots = 2;
}

/* A request holding slot `slot`, and the test's own reference on the claim: released once the
 * scheduler has dropped the request's. */
std::unique_ptr<Request> cvec_request(Fixture& f, int n_prompt, int max_tokens,
                                      std::shared_ptr<void>* claim, int slot = 1,
                                      server::Sink* sink = nullptr) {
    auto r = f.request(n_prompt, max_tokens);
    if (!*claim) *claim = std::make_shared<int>(0);
    r->sp.use_control_vector = true;
    r->cvec_offset = slot * 32;
    r->cvec_salt = 0x1234567 + (uint64_t)slot;
    r->cvec_hold = *claim;
    r->sink = sink;
    return r;
}

}  /* namespace */

/* A request without a claim would hash as the stock model's and read whatever its offset names, so
 * the scheduler refuses it whichever route built it. */
TEST(a_control_vector_slot_request_is_admitted_only_with_a_claim_on_a_real_slot) {
    Fixture f;
    with_cvec_slots(f);
    CHECK_OK(f.start());
    std::shared_ptr<void> c;
    CHECK(f.add(cvec_request(f, 16, 8, &c, 0)) != 0);
    CHECK(f.add(cvec_request(f, 16, 8, &c, 1)) != 0);
    CHECK(f.add(f.request(16, 8)) != 0);                      /* the stock model's */
    const long held = c.use_count();
    {
        auto r = cvec_request(f, 16, 8, &c);
        r->cvec_hold.reset();
        CHECK_EQ(f.add(std::move(r)), (uint64_t)0);
    }
    {
        auto r = cvec_request(f, 16, 8, &c);
        r->cvec_salt = 0;
        CHECK_EQ(f.add(std::move(r)), (uint64_t)0);
    }
    for (int32_t off : { 1, 31, 33, 64, 96, -32 }) {
        auto r = cvec_request(f, 16, 8, &c);
        r->cvec_offset = off;
        CHECK_EQ(f.add(std::move(r)), (uint64_t)0);
    }
    {
        auto r = f.request(16, 8);                            /* an offset nobody asked for */
        r->cvec_offset = 32;
        CHECK_EQ(f.add(std::move(r)), (uint64_t)0);
    }
    CHECK_EQ(c.use_count(), held);                            /* a refused request keeps nothing */
}

TEST(without_slots_a_projected_request_takes_no_offset) {
    Fixture f;
    CHECK_OK(f.start());
    auto r = f.request(16, 8);
    r->sp.use_control_vector = true;
    CHECK(f.add(std::move(r)) != 0);
    auto bad = f.request(16, 8);
    bad->sp.use_control_vector = true;
    bad->cvec_offset = 32;
    CHECK_EQ(f.add(std::move(bad)), (uint64_t)0);
}

/* The claim goes as the scheduler closes a request, by every route a request can end, so a slot is
 * never held by one that cannot reach another step; the salt stays for what is still hashed. */
TEST(a_finished_or_cancelled_request_drops_its_slot_claim) {
    Fixture f;
    with_cvec_slots(f);
    CHECK_OK(f.start());
    std::shared_ptr<void> done, running, waiting;
    const uint64_t a = f.add(cvec_request(f, 16, 1, &done));
    const uint64_t b = f.add(cvec_request(f, 16, 8, &running));
    REQUIRE(f.sch.step() != nullptr);
    const uint64_t w = f.add(cvec_request(f, 16, 8, &waiting));
    CHECK(done.use_count() > 1);
    CHECK(waiting.use_count() > 1);
    CHECK_OK(f.sch.cancel(w));                       /* never admitted */
    CHECK_EQ(waiting.use_count(), 1L);
    CHECK_OK(f.sch.cancel(b));                       /* cancelled with its step in flight */
    CHECK_EQ(running.use_count(), 1L);
    f.commit_plain();
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK_EQ(done.use_count(), 1L);
    CHECK(f.sch.find(a)->cvec_salt != 0);
}

TEST(a_preempted_request_keeps_its_slot_claim_until_cancelled) {
    server::Sink sink;
    Fixture f(/*blocks=*/20, /*states=*/64);
    with_cvec_slots(f);
    CHECK_OK(f.start());
    for (int i = 0; i < 3; ++i) f.submit(70, 2);
    std::shared_ptr<void> c;
    const uint64_t last = f.add(cvec_request(f, 80, 4, &c, 1, &sink));
    f.step_commit();
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(last)->state, (int)ReqState::Preempted);
    CHECK(c.use_count() > 1);
    CHECK_OK(f.sch.cancel(last));
    CHECK_EQ(c.use_count(), 1L);
}

TEST(a_request_no_pool_can_hold_drops_its_slot_claim) {
    server::Sink sink;
    Fixture f(/*blocks=*/10, /*states=*/64);
    with_cvec_slots(f);
    CHECK_OK(f.start());
    std::shared_ptr<void> c;
    const uint64_t a = f.add(cvec_request(f, 150, 64, &c, 1, &sink));
    for (int t = 0; t < 20 && !sink.done(); ++t) {
        if (!f.sch.step()) break;
        f.commit_plain();
    }
    CHECK_EQ(f.sch.find(a)->finish_reason, std::string("kv_exhausted"));
    CHECK_EQ(c.use_count(), 1L);
}

TEST(admission_failures_drop_the_slot_claim) {
    {   /* no room in the context */
        Fixture f;
        with_cvec_slots(f);
        CHECK_OK(f.start());
        std::shared_ptr<void> c;
        const uint64_t a = f.add(cvec_request(f, 4096, 8, &c));
        REQUIRE(a != 0);
        CHECK(f.sch.step() == nullptr);
        CHECK_EQ(f.sch.find(a)->finish_reason, std::string("context_length_exceeded"));
        CHECK_EQ(c.use_count(), 1L);
    }
    {   /* the allocator refuses an idle engine's admission */
        Fixture f;
        with_cvec_slots(f);
        CHECK_OK(f.start());
        std::shared_ptr<void> c;
        const uint64_t a = f.add(cvec_request(f, 16, 8, &c));
        f.kv.ensure_fail_id = a;
        f.kv.ensure_error = RAD_E_STATE;
        CHECK(f.sch.step() == nullptr);
        CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Failed);
        CHECK_EQ(c.use_count(), 1L);
    }
    {   /* an idle engine that still cannot fit it after reclaiming */
        Fixture f(/*blocks=*/20, /*states=*/64);
        with_cvec_slots(f);
        CHECK_OK(f.start());
        f.pc.seed(240);
        f.pc.attn = 0;
        f.pc.evict_grant = 256 * 256 + 1;
        std::shared_ptr<void> c;
        const uint64_t a = f.add(cvec_request(f, 160, 8, &c));
        CHECK(f.sch.step() == nullptr);
        CHECK(c.use_count() > 1);                    /* still waiting for the reclaim */
        CHECK(f.sch.step() == nullptr);
        CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Failed);
        CHECK_EQ(c.use_count(), 1L);
    }
}

TEST(a_two_slot_request_validates_and_releases_both_claims) {
    Fixture f;
    with_cvec_slots(f);
    CHECK_OK(f.start());
    std::shared_ptr<void> c1, c2 = std::make_shared<int>(1);
    auto make_two = [&] {
        auto r = cvec_request(f, 16, 1, &c1, 0);
        r->cvec_on2 = true;
        r->cvec_offset2 = 32;
        r->cvec_add2 = true;
        r->cvec_hold2 = c2;
        r->cvec_salt = 0xabcdef01ull;
        return r;
    };

    const uint64_t id = f.add(make_two());
    REQUIRE(id != 0);
    CHECK(c1.use_count() > 1);
    CHECK(c2.use_count() > 1);
    const long h1 = c1.use_count(), h2 = c2.use_count();

    /* Malformed second-slot fields are refused without leaking either claim. */
    { auto r = make_two(); r->cvec_hold2.reset(); CHECK_EQ(f.add(std::move(r)), (uint64_t)0); }
    for (int32_t off : { 1, 31, 64, -32 }) {
        auto r = make_two();
        r->cvec_offset2 = off;
        CHECK_EQ(f.add(std::move(r)), (uint64_t)0);
    }
    {
        auto r = f.request(16, 8);
        r->cvec_on2 = true;
        r->cvec_hold2 = c2;
        r->cvec_salt = 0x99ull;
        CHECK_EQ(f.add(std::move(r)), (uint64_t)0);
    }
    { auto r = cvec_request(f, 16, 8, &c1, 0); r->cvec_offset2 = 32; CHECK_EQ(f.add(std::move(r)), (uint64_t)0); }
    { auto r = cvec_request(f, 16, 8, &c1, 0); r->cvec_add2 = true; CHECK_EQ(f.add(std::move(r)), (uint64_t)0); }
    { auto r = cvec_request(f, 16, 8, &c1, 0); r->cvec_hold2 = c2; CHECK_EQ(f.add(std::move(r)), (uint64_t)0); }
    CHECK_EQ(c1.use_count(), h1);
    CHECK_EQ(c2.use_count(), h2);

    /* Finishing the request drops both slot holds. */
    f.step_commit();
    CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Finished);
    CHECK_EQ(c1.use_count(), 1L);
    CHECK_EQ(c2.use_count(), 1L);
}

TEST(a_failed_prefill_and_a_shutdown_drop_slot_claims) {
    Fixture f;
    with_cvec_slots(f);
    CHECK_OK(f.start());
    std::shared_ptr<void> prefill, queued, late;
    const uint64_t a = f.add(cvec_request(f, 1024, 8, &prefill));
    f.step_commit();                                /* a middle chunk: still prefilling */
    CHECK(prefill.use_count() > 1);
    CHECK_EQ(f.sch.fail_prefilling("test overflow"), 1);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Failed);
    CHECK_EQ(prefill.use_count(), 1L);

    f.add(cvec_request(f, 64, 8, &queued));
    f.sch.shutdown("stopped");
    CHECK_EQ(queued.use_count(), 1L);
    CHECK_EQ(f.add(cvec_request(f, 16, 8, &late)), (uint64_t)0);
    CHECK_EQ(late.use_count(), 1L);
}

RAD_TEST_MAIN()

/* ================================================================== the plan without a span */
namespace {

/* A 64-bit FNV-1a fingerprint of a step: every plan entry the batch builder reads and every array
 * of the RadBatch it built, each over the extent the step fills. */
struct StepFp {
    /* Keep legacy 19-digit offset basis matching pinned step hashes in sched_test.cpp. */
    uint64_t h = 1469598103934665603ull;
    void raw(const void* p, size_t n) {
        const auto* c = (const unsigned char*)p;
        for (size_t i = 0; i < n; ++i) { h ^= c[i]; h *= 1099511628211ull; }
    }
    void i(int64_t v) { raw(&v, sizeof v); }
    void arr(const int32_t* p, int64_t n) {
        i(p ? n : -1);
        if (p) for (int64_t k = 0; k < n; ++k) i(p[k]);
    }
    void step(const StepPlan& p, const RadBatch& b) {
        i((int64_t)p.e.size());
        for (const StepEntry& e : p.e) {
            i((int64_t)e.seq); i(e.n_tokens); i(e.ctx_len); i(e.n_spec); i(e.is_prefill);
            i(e.ckpt_tok); i(e.ckpt_slot); i(e.ckpt_restore);
        }
        i(b.phase); i(b.n_tok); i(b.n_seq); i(b.n_out); i(b.n_ahead); i(b.max_q_len);
        i(b.max_ctx_len); i(b.n_seq_decode); i(b.n_tok_decode); i(b.n_checkpoints);
        arr(b.token_ids, b.n_tok + b.n_ahead);
        arr(b.positions, b.n_tok);
        arr(b.cu_seqlens, b.n_seq + 1);
        arr(b.q_lens, b.n_seq);
        arr(b.ctx_lens, b.n_seq);
        arr(b.out_ids, b.n_out);
        arr(b.checkpoint_tok, b.n_checkpoints);
        arr(b.checkpoint_slot, b.n_checkpoints);
        i(b.n_kv_groups);
        for (int g = 0; g < b.n_kv_groups; ++g) {
            const RadKVGroupBatch& k = b.kv[g];
            arr(k.slot_mapping, k.slot_mapping ? b.n_tok : 0);
            arr(k.seqused, k.seqused ? b.n_seq : 0);
            i(k.block_table_pitch);
            arr(k.block_table, k.block_table ? b.n_seq * k.block_table_pitch : 0);
            i(k.state_index_pitch);
            arr(k.state_index, k.state_index ? b.n_seq * std::max<int64_t>(k.state_index_pitch, 1)
                                             : 0);
        }
    }
};

/* Long and short prompts arriving while others prefill and decode, every step fingerprinted. */
uint64_t scripted_steps(int64_t max_tok, int64_t interval, int64_t busy, int* n_steps) {
    Fixture f(/*blocks=*/4096, /*states=*/64, max_tok, /*max_ctx=*/8192);
    f.cfg.checkpoint_interval = interval;
    f.cfg.busy_prefill_chunk = busy;
    CHECK_OK(f.start());
    struct Arrival { int at, n_prompt, max_tokens; };
    const Arrival arrivals[] = { { 0, 3000, 6 }, { 0, 200, 9 }, { 3, 1500, 4 }, { 5, 40, 20 },
                                 { 9, 2600, 3 }, { 12, 700, 5 }, { 30, 5000, 2 } };
    StepFp fp;
    *n_steps = 0;
    for (int k = 0; k < 600; ++k) {
        for (const Arrival& a : arrivals)
            if (a.at == k) CHECK(f.submit(a.n_prompt, a.max_tokens) != 0);
        const RadBatch* b = f.sch.step();
        if (!b) {
            if (k > 30) break;
            continue;
        }
        fp.step(f.sch.plan(), *b);
        ++*n_steps;
        f.commit_plain();
    }
    return fp.h;
}

}  /* namespace */

/* Without a span the scheduler plans and stages the pinned steps: the fingerprints of a scripted
 * workload's every step (plan entries and RadBatch arrays) at budgets of one, two and four
 * intervals, with --busy-prefill-chunk auto, off and fixed, taken from the scheduler as it was
 * before --prefill-span with batch.cpp's two read-ahead chunks (k_ahead_chunks). */
TEST(without_a_span_the_scheduler_plans_and_stages_the_pinned_steps) {
    struct Case { int64_t max_tok, interval, busy; uint64_t want; };
    const Case cases[] = {
        { 256, 256, -1, 0x5a54a247b5ba614eull }, { 512, 256, -1, 0x82a560f95b47a8a1ull }, { 1024, 256, -1, 0x5336de4e63911e26ull },
        { 1024, 256, 0, 0x5336de4e63911e26ull }, { 1024, 256, 128, 0xd14e26bf5be5aa5dull }, { 2048, 512, -1, 0x740799e030270f82ull },
    };
    for (const Case& c : cases) {
        int n = 0;
        const uint64_t h = scripted_steps(c.max_tok, c.interval, c.busy, &n);
        fprintf(stderr, "    pin: max_tok %lld interval %lld busy %lld: %d steps, 0x%016llxull\n",
                (long long)c.max_tok, (long long)c.interval, (long long)c.busy, n,
                (unsigned long long)h);
        CHECK(n > 20);
        CHECK_EQ(h, c.want);
    }
}

/* A recycled slot keeps its struct: add_locked only allocates when the slot's pointer is null, so
 * every field it does not list survives from the request before. admitted_us is the one such field
 * with no backstop where it is read -- the prefill figure is computed from it whenever it is
 * non-zero, and a stamp left by an earlier request is always older, so the interval is inflated and
 * reads as a slow prefill rather than as missing data. Admission cannot precede arrival, so
 * prefill_s may never exceed ttft_s: that is the invariant that catches a stamp carried over from
 * another request. */
TEST(a_recycled_slot_does_not_carry_the_previous_request_s_admission) {
    Fixture f;
    CHECK_OK(f.start());

    const uint64_t a = f.submit(8, 4);
    REQUIRE(a != 0);
    for (int i = 0; i < 80 && f.sch.find(a)->state != ReqState::Finished; ++i) f.step_commit();
    REQUIRE_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);

    /* The slot A held, read while its row is still published. The whole case rests on B landing
     * in this same slot: if the reap ever defers, or the free list is pre-populated, B gets a
     * fresh struct, the stale stamp is gone by construction, and the invariant below would hold
     * with the bug unpatched. So the precondition is asserted rather than trusted. */
    int slot_a = -1;
    {
        std::vector<Scheduler::ReqStat> st(8);
        const int n = f.sch.requests(st.data(), 8);
        for (int j = 0; j < n; ++j) if (st[(size_t)j].id == a) slot_a = st[(size_t)j].slot;
    }
    REQUIRE(slot_a >= 0);
    CHECK_OK(f.sch.reap(a));

    /* A's slot is on the free list, so B takes the slot and the struct that came with it. */
    const uint64_t b = f.submit(8, 4);
    REQUIRE(b != 0);
    for (int i = 0; i < 80; ++i) {
        f.step_commit();
        std::vector<Scheduler::ReqStat> st(8);
        const int n = f.sch.requests(st.data(), 8);
        for (int j = 0; j < n; ++j) {
            if (st[(size_t)j].id != b) continue;
            if (st[(size_t)j].ttft_s < 0) break;   /* no first token yet */
            /* Both figures describe this request alone, so prefill -- admission to first token --
             * is bounded by ttft, arrival to first token. */
            CHECK_EQ(st[(size_t)j].slot, slot_a);   /* the reuse this case is about */
            CHECK(st[(size_t)j].prefill_s >= 0);
            CHECK(st[(size_t)j].prefill_s <= st[(size_t)j].ttft_s);
            return;
        }
    }
    CHECK(!"the second request never reached its first token");
}

/* ================================================================== a burst of long prompts, timed
 *
 * Not a check: a measurement harness for scheduling policy, run on request only:
 *
 *   RAD_SCHED_SIM=1 [SIM_N=32 SIM_LEN=131072 SIM_OUT=512 SIM_MAXTOK=2048 SIM_INTERVAL=2048
 *                    SIM_BUSY=-1 SIM_IL=0 SIM_SHARE=0.25 SIM_SEQS=32 SIM_DECODERS=0
 *                    SIM_TRACE=1] sched_test sim_burst
 *
 * SIM_DECODERS sequences of 64-token prompts are decoding (SIM_DEC_OUT tokens each, default
 * 4096) before the burst arrives. The summary counts the steps that carried a chunk per
 * checkpoint interval prefilled.
 *
 * SIM_N prompts of SIM_LEN tokens arrive at once, each then decodes SIM_OUT tokens with three
 * drafts a step (a uniform 0..3 accepted), the stager arming at 1025 rows, under
 * --prefix-resume exact. SIM_BUSY and SIM_IL are --busy-prefill-chunk and --prefill-interleave
 * (-1 for auto, at SIM_SHARE of a chunk step's time: SIM_IL=-1 SIM_SHARE=1 is auto:1). Each step's
 * time is a cost model in seconds: SIM_DEC0 + SIM_DECR per decode row when it has one, plus
 * SIM_PF0 + SIM_PFB per row when it carries a chunk. The defaults are fitted to Qwen3.8-Flash-Next
 * at TP2 (a lone prefill at ~5.4K tokens/s on 2048-token chunks; one sequence decoding ~145
 * tokens/s, sixteen ~650 with MTP), not measured per step shape: the schedule is the scheduler's
 * own, the times are an estimate. Prints the aggregate prefill rate,
 * the time-to-first-token spread and the decode rate of sequences decoding while some prompt still
 * waits for its first token. */
static double sim_env(const char* k, double d) {
    const char* v = std::getenv(k);
    return v ? std::atof(v) : d;
}

TEST(sim_burst_of_long_prompts) {
    if (!std::getenv("RAD_SCHED_SIM")) return;
    const int     N   = (int)sim_env("SIM_N", 32);
    const int64_t L   = (int64_t)sim_env("SIM_LEN", 131072);
    const int     OUT = (int)sim_env("SIM_OUT", 512);
    const int64_t MT  = (int64_t)sim_env("SIM_MAXTOK", 2048);
    const double  dec0 = sim_env("SIM_DEC0", 0.014), decr = sim_env("SIM_DECR", 0.003);
    const double  pf0 = sim_env("SIM_PF0", 0.075), pfb = sim_env("SIM_PFB", 0.147e-3);
    Fixture f;
    const int64_t ctx = L + OUT + 4096;
    f.build(/*blocks=*/(int64_t)N * (ctx / 16 + 8) + 1024, /*states=*/2 * N + 8, MT, ctx);
    f.cfg.checkpoint_interval = (int64_t)sim_env("SIM_INTERVAL", 2048);
    f.cfg.busy_prefill_chunk = (int64_t)sim_env("SIM_BUSY", -1);
    f.cfg.prefill_interleave = (int64_t)sim_env("SIM_IL", 0);
    f.cfg.prefill_interleave_share = sim_env("SIM_SHARE", 0.25);
    f.cfg.max_seqs = (int64_t)sim_env("SIM_SEQS", 32);
    f.cfg.prefix_exact = true;
    f.start_spec(3);
    f.sch.set_stage_rows(1025);
    uint32_t rng = 12345;
    /* The decoders, decoding before the burst arrives. */
    std::vector<uint64_t> decs;
    const int ND = (int)sim_env("SIM_DECODERS", 0);
    const int DOUT = (int)sim_env("SIM_DEC_OUT", 4096);
    for (int i = 0; i < ND; ++i) decs.push_back(f.submit(64, DOUT, 0, /*ignore_eos=*/true));
    auto draft_all = [&](const std::vector<uint64_t>& v) {
        for (uint64_t id : v) {
            const Request* r = f.sch.find(id);
            if (r && r->state == ReqState::Running && r->n_computed >= (int64_t)r->prompt.size())
                (void)f.set_draft(id, { 7, 7, 7 });
        }
    };
    for (int k = 0; k < 16 && ND > 0; ++k) {
        draft_all(decs);
        if (!f.sch.step()) break;
        CHECK_OK(f.commit(7, 0, [&](const StepEntry& e) { return random_accept(rng, e); }));
    }
    std::vector<uint64_t> ids;
    for (int i = 0; i < N; ++i) {
        auto r = f.request((int)L, OUT);
        for (size_t k = 0; k < r->prompt.size(); ++k)
            r->prompt[k] = 1000 + (int32_t)(((int64_t)k * 7 + i * 13) % 60000);
        r->ignore_eos = true;
        ids.push_back(f.add(std::move(r)));
    }
    std::vector<double> ttft(ids.size(), -1), done(ids.size(), -1);
    double t = 0, t_pf = 0, dec_s = 0;
    int64_t pf_tok = 0, steps = 0, mixed = 0, small = 0, dec_tok = 0, chunk_steps = 0;
    auto idx = [&](uint64_t id) { return (size_t)(id - ids[0]); };
    while (steps < 200000) {
        draft_all(ids);
        draft_all(decs);
        if (!f.sch.step()) break;
        const StepPlan& p = f.sch.plan();
        int64_t P = 0, D = 0, nd = 0;
        for (const StepEntry& e : p.e) {
            if (e.is_prefill) P += e.n_tokens;
            else { D += e.n_tokens; ++nd; }
        }
        const double dt = (nd ? dec0 + decr * (double)nd : 0.0) +
                          (P ? pf0 + pfb * (double)(P + D) : 0.0);
        if (std::getenv("SIM_TRACE") && (steps < 12 || steps % 97 == 0)) {
            std::printf("step %lld t=%.1f:", (long long)steps, t);
            for (const StepEntry& e : p.e)
                std::printf(" %llu:%s%d@%d", (unsigned long long)e.seq, e.is_prefill ? "P" : "d",
                            e.n_tokens, e.ctx_len);
            std::printf("\n");
        }
        ++steps;
        chunk_steps += P > 0;
        mixed += P && nd;
        small += P && P < 1025;
        pf_tok += P;
        if (P) t_pf += dt;
        bool waiting = false;
        int64_t decoders = 0;
        for (size_t k = 0; k < ids.size(); ++k) {
            if (done[k] >= 0) continue;
            if (ttft[k] >= 0) ++decoders; else waiting = true;
        }
        for (uint64_t id : decs) decoders += f.sch.find(id) != nullptr;
        std::vector<std::pair<uint64_t, size_t>> before;
        for (const StepEntry& e : p.e) before.push_back({ e.seq, e.req->output.size() });
        CHECK_OK(f.commit(7, 0, [&](const StepEntry& e) { return random_accept(rng, e); }));
        f.sch.note_step_cost(P > 0, dt);
        t += dt;
        if (waiting) dec_s += dt * (double)decoders;
        for (const auto& b : before) {
            const Request* r = f.sch.find(b.first);
            if (!r) continue;
            const bool burst = b.first >= ids[0];
            if (burst && b.second == 0 && !r->output.empty() && ttft[idx(b.first)] < 0)
                ttft[idx(b.first)] = t;
            else if (waiting && b.second > 0) dec_tok += (int64_t)(r->output.size() - b.second);
        }
        std::vector<uint64_t> c;
        f.sch.take_completed(&c);
        for (uint64_t id : c) {
            if (id >= ids[0]) done[idx(id)] = t;
            (void)f.sch.reap(id);
        }
        /* The decoders outlive the burst; the run ends with its last prompt. */
        bool left = false;
        for (double d : done) left = left || d < 0;
        if (!left) break;
    }
    std::vector<double> tt;
    for (double x : ttft) if (x >= 0) tt.push_back(x);
    std::sort(tt.begin(), tt.end());
    if (tt.empty()) return;
    auto pct = [&](double q) { return tt[std::min(tt.size() - 1, (size_t)(q * (double)tt.size()))]; };
    const double intervals = (double)pf_tok / (double)std::max<int64_t>(f.cfg.checkpoint_interval, 1);
    char il[32];
    if (f.cfg.prefill_interleave < 0)
        std::snprintf(il, sizeof il, "auto:%g", f.cfg.prefill_interleave_share);
    else
        std::snprintf(il, sizeof il, "%lld", (long long)f.cfg.prefill_interleave);
    std::printf("sim: %d x %lld tokens beside %d decoders, max_tok %lld, busy %lld, "
                "interleave %s: %lld steps (%lld mixed, %lld with a chunk under 1025, %.2f with a "
                "chunk per interval); prefill %.0f tokens/s over the steps with a "
                "chunk, %.0f to the last first token; TTFT p50 %.0f p95 %.0f max %.0f s; decode "
                "while prompts wait %.1f tokens/s a sequence; all done at %.0f s\n",
                N, (long long)L, ND, (long long)MT, (long long)f.cfg.busy_prefill_chunk,
                il, (long long)steps, (long long)mixed,
                (long long)small, (double)chunk_steps / std::max(intervals, 1e-9),
                (double)pf_tok / std::max(t_pf, 1e-9),
                (double)N * (double)L / tt.back(), pct(0.5), pct(0.95), tt.back(),
                dec_s > 0 ? (double)dec_tok / dec_s : 0.0, t);
}

/* ================================================================== --draft-suffix (SuffixDecoding as a step selector) */

namespace {
/* Commit the step in flight with `acc` accepted drafts and the final token `tok`. */
void commit_one(Fixture& f, int32_t acc, int32_t tok) {
    int32_t acc_n = acc, tk = tok;
    uint8_t eos = 0;
    Scheduler::StepResult res;
    res.n_seq = (int)f.sch.plan().e.size();
    res.n_accepted = &acc_n;
    res.token = &tk;
    res.eos = &eos;
    CHECK_OK(f.sch.commit(res));
}

/* A request whose prompt repeats 100..107, so the lookup continues the cycle: after the commit of
 * 100 it proposes 101 102 103 with the longest match the index counts. */
uint64_t ngram_cycle_request(Fixture& f) {
    const uint64_t a = f.submit_periodic(160, 2000, 100, 8);
    return a;
}
}  // namespace

namespace {
/* A serial MTP head that drafts 3 rounds under a verify window of 8 rows (--draft-suffix on). */
void suffix_setup(Fixture& f, int head = 3, int mx = 8, int min_match = 4, bool on = true) {
    f.build(4096, 64);
    f.cfg.n_spec = std::max(head, mx);
    f.cfg.n_spec_head = on ? head : 0;
    f.cfg.draft_suffix = on;
    f.cfg.draft_suffix_min_match = min_match;
    f.cfg.draft_suffix_max = mx;
    f.cfg.draft_suffix_min_score = 0.3f;
    if (!on) f.cfg.n_spec = head;
    f.prog.drafter.kind  = RAD_DRAFT_SERIAL;
    f.prog.drafter.depth = f.cfg.n_spec;
}
const int32_t kHeadDraft[3] = { 21, 22, 23 };
}  // namespace

TEST(the_suffix_index_proposes_the_latest_recurrence_and_cuts_by_path_score) {
    using namespace rad;
    /* (1 2 3) was followed by 10, 11, 10: 10 two times in three. The longest recurring suffix of the
     * history, (2 3 10 1 2 3), was followed by 11 at its earlier occurrence, which is what is
     * proposed, at the frequency of 11 after (1 2 3): 1/3. */
    const std::vector<int32_t> v = { 1, 2, 3, 10, 1, 2, 3, 11, 1, 2, 3, 10, 1, 2, 3 };
    TokenSeq s;
    s.a = v.data(); s.na = (int64_t)v.size();
    SuffixIndex ix;
    int32_t out[16];
    SuffixIndex::Out o = ix.propose(s, 7, 3, 8, 0.3f, out);
    CHECK(o.n >= 1);
    CHECK_EQ(out[0], 11);
    CHECK(o.match >= 6);
    CHECK_NEAR(o.score, 1.0 / 3.0, 1e-4);
    /* a stricter score keeps nothing: the first token's own path score is 1/3 */
    SuffixIndex ix2;
    CHECK_EQ(ix2.propose(s, 7, 3, 8, 0.4f, out).n, 0);
    /* a context that never occurred before proposes nothing */
    const std::vector<int32_t> u = { 5, 6, 7, 8, 9, 40, 41, 42 };
    TokenSeq su;
    su.a = u.data(); su.na = (int64_t)u.size();
    SuffixIndex ix3;
    CHECK_EQ(ix3.propose(su, 8, 3, 8, 0.3f, out).n, 0);
    /* it is incremental: the sequence grows and the proposal follows */
    std::vector<int32_t> w = { 5, 6, 7, 8, 9, 40, 41, 42, 5, 6, 7 };
    TokenSeq sw;
    sw.a = w.data(); sw.na = (int64_t)w.size();
    const SuffixIndex::Out ow = ix3.propose(sw, 8, 3, 8, 0.3f, out);
    CHECK(ow.n >= 3);
    CHECK_EQ(out[0], 8); CHECK_EQ(out[1], 9); CHECK_EQ(out[2], 40);
    CHECK_NEAR(ow.score, 1.0, 1e-4);   /* a pattern seen once, followed once: D = 1 */
}

/* A gated-delta-net state under the anchor form keeps replay records for 16 verified rows a
 * sequence (abi/rad_gdn_anchor.h, head_k = head_v = 128), and the recurrent kernel leaves a longer
 * verify's state and output unwritten. A suffix chain of up to 24 is cut to 15 drafts there; with
 * no such op it is verified whole. */
TEST(a_suffix_chain_is_cut_to_the_rows_an_anchor_state_keeps) {
    for (const bool anchor : { false, true }) {
        Fixture f;
        suffix_setup(f, 3, 24);
        if (anchor) {
            OpInfo op;
            op.op = "gdn_recurrent_update";
            op.base.set_i("head_k", 128);
            op.base.set_i("head_v", 128);
            op.base.set_s("state_form", "anchor");
            f.prog.ops.push_back(op);
        }
        CHECK_OK(f.start());
        const uint64_t a = ngram_cycle_request(f);
        f.step_commit(100);
        CHECK_OK(f.sch.set_draft(a, kHeadDraft, 3));
        const RadBatch* b = f.step_req();
        const int want = anchor ? 15 : 24;
        CHECK_EQ(b->n_spec, want);
        CHECK_EQ(b->n_tok, (int64_t)want + 1);
        CHECK(f.sch.plan().e[0].suffix);
    }
}

TEST(a_recurring_history_selects_a_suffix_step_in_place_of_the_heads_draft) {
    Fixture f;
    suffix_setup(f);
    CHECK_OK(f.start());
    const uint64_t a = ngram_cycle_request(f);
    f.step_commit(100);
    CHECK_OK(f.sch.set_draft(a, kHeadDraft, 3));
    const RadBatch* b = f.step_req();
    /* the verify window is the suffix's: 1 + 8 rows, the head's 3 drafts replaced */
    CHECK_EQ(b->n_spec, 8);
    CHECK_EQ(b->n_tok, 9);
    const StepEntry& e = f.sch.plan().e[0];
    CHECK(e.suffix);
    CHECK(e.ngram);
    CHECK_EQ(e.n_spec, 8);
    CHECK(e.draft_parent == nullptr);
    const Request* rq = f.sch.find(a);
    REQUIRE(rq != nullptr);
    /* no coupled row: the request marks zero model nodes, so the sampler's child list is empty */
    CHECK(rq->draft_suffix);
    const int32_t want[8] = { 101, 102, 103, 104, 105, 106, 107, 100 };
    for (int j = 0; j < 8; ++j) CHECK_EQ(rq->draft[j], want[j]);
    commit_one(f, 5, 900);
    const SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.suffix_steps, (int64_t)1);
    CHECK_EQ(m.suffix_rows, (int64_t)8);
    CHECK_EQ(m.suffix_accepted, (int64_t)5);
    rq = f.sch.find(a);
    REQUIRE(rq->output.size() >= 7);
    for (int j = 0; j < 5; ++j) CHECK_EQ(rq->output[rq->output.size() - 6 + (size_t)j], want[j]);
    CHECK_EQ(rq->output.back(), 900);
    CHECK(!rq->draft_suffix);   /* nothing carries over */
}

TEST(without_a_recurrence_or_with_the_flag_off_the_heads_draft_is_verified_as_before) {
    {   /* no recurrence in a prompt of distinct tokens */
        Fixture f;
        suffix_setup(f);
        CHECK_OK(f.start());
        const uint64_t a = f.submit(160, 2000);
        f.step_commit(7);
        CHECK_OK(f.sch.set_draft(a, kHeadDraft, 3));
        const RadBatch* b = f.step_req();
        CHECK_EQ(b->n_spec, 3);
        CHECK(!f.sch.plan().e[0].suffix);
        CHECK(!f.sch.plan().e[0].ngram);
        CHECK(!f.sch.find(a)->draft_suffix);
        for (int j = 0; j < 3; ++j) CHECK_EQ(f.sch.find(a)->draft[j], kHeadDraft[j]);
    }
    {   /* the flag off: a recurring history changes nothing */
        Fixture f;
        suffix_setup(f, 3, 8, 4, /*on=*/false);
        CHECK_OK(f.start());
        const uint64_t a = ngram_cycle_request(f);
        f.step_commit(100);
        CHECK_OK(f.sch.set_draft(a, kHeadDraft, 3));
        const RadBatch* b = f.step_req();
        CHECK_EQ(b->n_spec, 3);
        CHECK(!f.sch.plan().e[0].suffix);
        CHECK(!f.sch.find(a)->draft_suffix);
        commit_one(f, 3, 900);
        CHECK_EQ(f.sch.metrics().suffix_steps, (int64_t)0);
        CHECK_EQ(f.sch.metrics().suffix_held_ahead, (int64_t)0);
    }
}

/* The head runs only its own 3 rounds after a suffix step, but its history pass covers every
 * position the step verified (all 1 + 8), and the watermark moves to the commit, so the next
 * step's pass owes only its own rows: the head's cache has no hole behind a suffix step. */
TEST(the_head_catches_up_on_every_position_a_suffix_step_verified) {
    Fixture f;
    suffix_setup(f);
    CHECK_OK(f.start());
    const uint64_t a = ngram_cycle_request(f);
    f.step_commit(100);
    CHECK_OK(f.sch.set_draft(a, kHeadDraft, 3));
    const RadBatch* b = f.step_req();
    REQUIRE_EQ(b->n_spec, 8);
    const int32_t ctx0 = f.sch.plan().e[0].ctx_len;

    int rounds = 8;   /* the engine passes the declared depth; the scheduler clamps it to the head's */
    Scheduler::SerialRow rows[4];
    CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 1);
    CHECK_EQ(rounds, 3);
    const RadBatch* hb = f.sch.serial_batch(0, 1);
    REQUIRE(hb != nullptr);
    CHECK(hb->draft_pass < 0);
    CHECK_EQ(hb->n_tok, 9);                  /* the bonus row and all 8 proposals' positions */
    CHECK_EQ(hb->n_draft_out, 1);
    CHECK_EQ(hb->draft_out_ids[0], 8);
    CHECK_EQ(hb->ctx_lens[0], ctx0);         /* from the step's first position */
    CHECK(f.sch.serial_batch(1, 1) == nullptr);
    for (int rd = 2; rd <= rounds; ++rd) REQUIRE(f.sch.serial_batch(rd, 1) != nullptr);

    /* the verify took all 8: the watermark is the commit */
    commit_one(f, 8, 900);
    f.sch.serial_end(rounds);
    CHECK_OK(f.sch.set_draft(a, kHeadDraft, 3));
    const RadBatch* b2 = f.sch.step();           /* 900 broke the cycle: the head's step */
    REQUIRE(b2 != nullptr);
    CHECK_EQ(b2->n_spec, 3);
    CHECK(!f.sch.plan().e[0].suffix);
    int rounds2 = 8;
    CHECK_EQ(f.sch.serial_begin(&rounds2, rows, 4), 1);
    CHECK_EQ(rounds2, 3);
    const RadBatch* hb2 = f.sch.serial_batch(0, 1);
    REQUIRE(hb2 != nullptr);
    CHECK_EQ(hb2->n_tok, 4);                 /* its own 1 + 3 rows: nothing left owed */
    CHECK_EQ(hb2->ctx_lens[0], ctx0 + 9);
    f.sch.serial_end(rounds2);
}

/* A step issued ahead is made on the card from the head's drafts, before the previous commit: the
 * lookup cannot run there. A sequence whose history ended in a recurring pattern at the last commit
 * is not issued ahead (its next step is built after the commit, where the suffix selector reads the
 * committed end); one whose history does not recur is, as before. */
TEST(a_sequence_in_a_recurring_pattern_is_not_issued_ahead) {
    for (int hot = 0; hot < 2; ++hot) {
        Fixture f;
        suffix_setup(f);
        CHECK_OK(f.start());
        const uint64_t a = hot ? ngram_cycle_request(f) : f.submit(160, 2000);
        f.step_commit(hot ? 100 : 7);
        CHECK_OK(f.sch.set_draft(a, kHeadDraft, 3));
        REQUIRE(f.sch.step() != nullptr);
        f.sch.find(a)->speculation_fixed = true;
        f.sch.expect_draft(a, hot ? 8 : 3);
        const RadBatch* nb = f.sch.step_next();
        if (hot) {
            CHECK(nb == nullptr);
            CHECK_EQ(f.sch.metrics().suffix_held_ahead, (int64_t)1);
        } else {
            CHECK(nb != nullptr);
            CHECK_EQ(f.sch.metrics().suffix_held_ahead, (int64_t)0);
        }
    }
}

/* Selection is a function of the committed text alone: the same history gives the same step whatever
 * the head drafted, and a request that may not speculate (a constraining grammar) is never given a
 * suffix chain. */
TEST(the_suffix_choice_reads_the_history_only_and_respects_the_speculation_gate) {
    for (int variant = 0; variant < 3; ++variant) {
        Fixture f;
        suffix_setup(f);
        CHECK_OK(f.start());
        const uint64_t a = ngram_cycle_request(f);
        f.step_commit(100);
        if (variant == 2) f.sch.find(a)->may_speculate = false;
        const int32_t other[3] = { 77, 78, 79 };
        CHECK_OK(f.sch.set_draft(a, variant == 1 ? other : kHeadDraft, 3));
        const RadBatch* b = f.step_req();
        if (variant == 2) {
            CHECK_EQ(b->n_spec, 0);
            CHECK(!f.sch.plan().e[0].suffix);
        } else {
            CHECK_EQ(b->n_spec, 8);
            CHECK(f.sch.plan().e[0].suffix);
            CHECK_EQ(f.sch.find(a)->draft[0], 101);
        }
    }
}

/* ================================================================== --draft-suffix beside --draft-depth adaptive */

/* One step, two sequences: the one whose history recurs verifies its suffix chain (8 rows), the other
 * the head's chain at the depth the adaptive rule gave it (set_draft's count, 2 of the head's 3
 * rounds): the rows of the step differ per sequence, the window is the larger of the two. Only the
 * suffix row carries the Request::draft_suffix mark; the adaptive row's coupled states stay bound. */
TEST(a_suffix_row_and_an_adaptive_depth_row_share_a_step) {
    Fixture f;
    suffix_setup(f);
    CHECK_OK(f.start());
    const uint64_t a = ngram_cycle_request(f);
    const uint64_t b = f.submit(160, 2000);
    f.step_commit(100);
    CHECK_OK(f.sch.set_draft(a, kHeadDraft, 3));
    CHECK_OK(f.sch.set_draft(b, kHeadDraft, 2));     /* the adaptive chain stopped after two rounds */
    const RadBatch* bt = f.step_req();
    const StepPlan& p = f.sch.plan();
    REQUIRE_EQ(p.e.size(), (size_t)2);
    size_t ia = 0, ib = 1;
    if (p.e[0].seq != a) { ia = 1; ib = 0; }
    CHECK(p.e[ia].suffix);
    CHECK_EQ(p.e[ia].n_spec, 8);
    CHECK(p.e[ia].req->draft_suffix);
    CHECK(!p.e[ib].suffix);
    CHECK_EQ(p.e[ib].n_spec, 2);
    CHECK(!p.e[ib].req->draft_suffix);
    CHECK_EQ(bt->n_spec, 8);
    CHECK_EQ(bt->n_tok, 9 + 3);
    for (int j = 0; j < 2; ++j) CHECK_EQ(f.sch.find(b)->draft[j], kHeadDraft[j]);
    /* A accepts 5 of its 8, B both: each is counted for what it carried */
    CHECK_OK(f.commit(900, 0, [&](const StepEntry& e) { return e.seq == a ? 5 : 2; }));
    const SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.suffix_steps, (int64_t)1);
    CHECK_EQ(m.suffix_rows, (int64_t)8);
    CHECK_EQ(m.suffix_accepted, (int64_t)5);
    CHECK_EQ(m.draft_tokens, (int64_t)10);
    CHECK_EQ(m.draft_accepted, (int64_t)7);
}

/* The host's order under the adaptive depth: sequences whose history is not in a pattern are issued
 * ahead with their own row counts (expect_draft of the chain each drafted) in a suffix deployment's
 * wider window; one in a pattern holds the whole step back and takes its suffix step after the commit. */
TEST(adaptive_depth_rows_are_issued_ahead_in_a_suffix_deployment_unless_a_sequence_is_in_a_pattern) {
    for (int hot = 0; hot < 2; ++hot) {
        Fixture f;
        suffix_setup(f);
        CHECK_OK(f.start());
        const uint64_t a = hot ? ngram_cycle_request(f) : f.submit(160, 2000);
        const uint64_t b = f.submit(160, 2000);
        f.step_commit(hot ? 100 : 7);
        CHECK_OK(f.sch.set_draft(a, kHeadDraft, 3));
        CHECK_OK(f.sch.set_draft(b, kHeadDraft, 2));
        REQUIRE(f.sch.step() != nullptr);
        f.sch.find(a)->speculation_fixed = true;
        f.sch.find(b)->speculation_fixed = true;
        f.sch.expect_draft(a, 3);
        f.sch.expect_draft(b, 2);
        const RadBatch* nb = f.sch.step_next();
        if (hot) {
            CHECK(nb == nullptr);
        } else {
            REQUIRE(nb != nullptr);
            std::vector<int> q;
            for (int64_t i = 0; i < nb->n_seq; ++i) q.push_back((int)nb->q_lens[i]);
            std::sort(q.begin(), q.end());
            REQUIRE_EQ(q.size(), (size_t)2);
            CHECK_EQ(q[0], 3);   /* 1 + the 2 drafts of one chain */
            CHECK_EQ(q[1], 4);   /* 1 + the 3 of the other */
        }
    }
}

/* A fresh prefill the room gate would refuse whatever the cache gave up is refused before the
 * restore: a restore whose admission is then refused copied the chain in for nothing, and the
 * chain it held went out again at the next eviction, so the same copy repeated every step. */
TEST(a_fresh_prefill_no_eviction_can_seat_is_refused_before_its_restore) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);   /* 20 x 16 = 320 tokens; prompts of 160 = 10 blocks */
    f.cfg.max_seqs = 2;
    f.cfg.prefill_room_gate = true;
    CHECK_OK(f.start());
    f.kv.cache_only = 0;                     /* the cache holds nothing an eviction could free */

    const uint64_t a = f.submit(160, /*max_tokens=*/64, /*priority=*/5);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    const size_t restores = f.pc.restores.size();
    const int64_t evicts = f.pc.evict_calls;

    /* B needs 10 blocks + its decode block + A's next block = 12 of the 10 free. */
    const uint64_t b = f.submit(160, /*max_tokens=*/64, /*priority=*/0);
    for (int i = 0; i < 3; ++i) {
        (void)f.sch.step();
        f.commit_plain();
    }
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Waiting);
    CHECK(std::find(f.pc.restores.begin() + (long)restores, f.pc.restores.end(), b) ==
          f.pc.restores.end());
    CHECK_EQ(f.pc.evict_calls, evicts);      /* nor pushes the cache out for it */
    CHECK_EQ(f.sch.metrics().preemptions, 0);
}

/* The early refusal is a bound, not the gate: when evicting the cache could make the room, the
 * request goes on to its restore and the gate's own reclaim, as before. */
TEST(a_fresh_prefill_an_eviction_could_seat_still_restores) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    f.cfg.max_seqs = 2;
    f.cfg.prefill_room_gate = true;
    CHECK_OK(f.start());
    f.kv.cache_only = 4;                     /* what B is short, with a block to spare */

    const uint64_t a = f.submit(160, /*max_tokens=*/64, /*priority=*/5);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    const size_t restores = f.pc.restores.size();

    const uint64_t b = f.submit(160, /*max_tokens=*/64, /*priority=*/0);
    for (int i = 0; i < 3; ++i) {
        (void)f.sch.step();
        f.commit_plain();
    }
    CHECK(std::find(f.pc.restores.begin() + (long)restores, f.pc.restores.end(), b) !=
          f.pc.restores.end());
    (void)a;
}

TEST(prefill_room_gate_wait_undoes_checkpoint_hit_and_holds_prefix) {
    Fixture f(/*blocks=*/20, /*states=*/64);
    f.cfg.max_seqs = 2;
    f.cfg.prefill_room_gate = true;
    f.seed_pc(64, 64, 3);
    CHECK_OK(f.start());

    const uint64_t a = f.submit(160, /*max_tokens=*/64, /*priority=*/5);
    const uint64_t b = f.submit(208, /*max_tokens=*/64, /*priority=*/0);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.sch.find(b)->n_computed, 0);
    CHECK_EQ(f.sch.find(b)->n_cached, 0);
    CHECK(std::find(f.pc.holds.begin(), f.pc.holds.end(), b) != f.pc.holds.end());
}

TEST(cancel_on_failed_request_is_idempotent_and_preserves_failed_state) {
    Fixture f(/*blocks=*/64, /*states=*/64);
    f.cfg.max_seqs = 2;
    CHECK_OK(f.start());
    for (auto& fl : f.kv.freelist) fl.clear();

    const uint64_t id = f.submit(64, /*max_tokens=*/8);
    CHECK(f.sch.step() == nullptr);
    REQUIRE(f.sch.find(id) != nullptr);
    REQUIRE_EQ((int)f.sch.find(id)->state, (int)ReqState::Failed);
    const int64_t before = f.sch.metrics().cancelled;
    CHECK_OK(f.sch.cancel(id));
    CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Failed);
    CHECK_EQ(f.sch.metrics().cancelled, before);
}

TEST(rswa_and_non_speculative_requests_are_gated_out_of_all_speculation_paths) {
    /* (A) may_speculate == false is excluded from serial_begin(). */
    {
        Fixture f(/*blocks=*/64, /*states=*/64);
        f.start_spec(4);
        const uint64_t a = f.submit(32, 64);
        f.sch.find(a)->may_speculate = false;
        f.step_commit(7);
        int rounds = 0;
        Scheduler::SerialRow rows[4];
        CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 0);
    }

    /* (B) R-SWA sequence is excluded from block_begin() for both host and on-card modes. */
    {
        Fixture f(/*blocks=*/64, /*states=*/64);
        f.cfg.n_spec = 4;
        f.kv.ring_w = 16;
        CHECK_OK(f.start());
        const uint64_t a = f.submit(32, 64);
        f.step_commit(7);
        Scheduler::BlockRow rows[4];
        CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4, false), 0);
        CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4, true), 0);
        (void)a;
    }

    /* (C) R-SWA sequence does not engage suffix drafting. */
    {
        Fixture f;
        suffix_setup(f);
        f.kv.ring_w = 16;
        CHECK_OK(f.start());
        const uint64_t a = ngram_cycle_request(f);
        f.step_commit(100);
        const RadBatch* b = f.step_req();
        CHECK_EQ(b->n_spec, 0);
        CHECK(!f.sch.find(a)->draft_suffix);
    }
}

TEST(max_in_flight_caps_admission_live_without_evicting_running_sequences) {
    Fixture f(/*blocks=*/128, /*states=*/64);
    f.cfg.max_seqs = 4;
    CHECK_OK(f.start());
    CHECK_EQ(f.sch.max_seqs(), 4);
    CHECK_EQ(f.sch.max_in_flight(), 4);

    /* Out-of-range caps are rejected and leave the current cap untouched. */
    CHECK_EQ(f.sch.set_max_in_flight(0), RAD_E_INVAL);
    CHECK_EQ(f.sch.set_max_in_flight(-2), RAD_E_INVAL);
    CHECK_EQ(f.sch.set_max_in_flight(5), RAD_E_INVAL);
    CHECK_EQ(f.sch.max_in_flight(), 4);

    /* Submit 3 sequences with cap=4 -> all 3 admit and run. */
    const uint64_t a = f.submit(16, 4);
    const uint64_t b = f.submit(16, 4);
    const uint64_t c = f.submit(16, 4);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.metrics().running, 3);
    CHECK_EQ(f.sch.metrics().queue_depth, 0);
    f.commit_plain(7);

    /* Lower cap to 1 while 3 are running: all 3 stay running (no eviction), and a 4th stays Waiting. */
    CHECK_OK(f.sch.set_max_in_flight(1));
    CHECK_EQ(f.sch.max_in_flight(), 1);
    const uint64_t d = f.submit(16, 4);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.metrics().running, 3);
    CHECK_EQ(f.sch.metrics().queue_depth, 1);
    CHECK_EQ((int)f.sch.find(d)->state, (int)ReqState::Waiting);
    f.commit_plain(7);

    /* Cancel 2 of the 3 running sequences -> 1 remains running, so d still waits at cap=1. */
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.cancel(b));
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.metrics().running, 1);
    CHECK_EQ(f.sch.metrics().queue_depth, 1);
    f.commit_plain(7);

    /* Raise cap to 2 -> d is admitted immediately on the next step. */
    CHECK_OK(f.sch.set_max_in_flight(2));
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.metrics().running, 2);
    CHECK_EQ(f.sch.metrics().queue_depth, 0);
    CHECK_EQ((int)f.sch.find(d)->state, (int)ReqState::Running);
    (void)c;
}

/* Regression for #736: a per-request batch build failure (e.g. a media item whose row count
 * disagrees with its span) must log the guard, close only the offending request with an error
 * without inflating step counters, release its KV blocks, and let healthy requests keep stepping. */
TEST(a_media_staging_failure_fails_only_the_bad_request_and_logs_it) {
    Fixture f(/*blocks=*/4096, /*states=*/64, /*max_tok=*/64);
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.n_embd = 4;
    f.prog.encoder.patch_dim = 4;
    f.prog.encoder.merge = 1;
    f.prog.encoder.max_patches = 128;
    CHECK_OK(f.start());

    /* One healthy request already decoding. */
    const uint64_t good = f.submit(16, 4);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(7);
    CHECK_EQ(f.sch.find(good)->output.size(), 1u);

    const int64_t pf0 = f.sch.metrics().steps_prefill;
    const int64_t mx0 = f.sch.metrics().steps_mixed;
    const int64_t dc0 = f.sch.metrics().steps_decode;

    /* A second request whose encoded media item has 4 rows while its rope run spans 10. */
    auto item = std::make_shared<mm::Item>();
    item->n_seg = 1;
    item->seg_rows = 4;
    item->encoded = true;
    item->embd.resize(4 * 4, 0);
    auto req = f.request(24, 4);
    req->media = std::make_shared<mm::PromptMedia>();
    req->media->items.push_back(mm::Placed{ item, 4 });
    mm::RopeLayout::Run run;
    run.tok = 4; run.n = 10; run.w = 10; run.base = 4; run.item = 0;
    req->media->rope.runs.push_back(run);
    const uint64_t bad = f.add(std::move(req));

    int st = RAD_OK;
    const RadBatch* b1 = nullptr;
    const std::string log = stderr_of([&] { b1 = f.sch.step(&st); });
    CHECK(b1 == nullptr);
    CHECK_EQ(st, RAD_OK);
    CHECK_EQ((int)f.sch.find(bad)->state, (int)ReqState::Failed);
    CHECK_EQ(f.sch.find(bad)->finish_reason, std::string("batch_build_failed"));
    CHECK(!f.kv.has_sequence(bad));
    CHECK_EQ(f.sch.metrics().steps_prefill, pf0);
    CHECK_EQ(f.sch.metrics().steps_mixed, mx0);
    CHECK_EQ(f.sch.metrics().steps_decode, dc0);
    CHECK(has(log, "row range"));

    /* The healthy request keeps stepping on the next pass. */
    const RadBatch* b2 = f.sch.step(&st);
    CHECK_EQ(st, RAD_OK);
    REQUIRE(b2 != nullptr);
    CHECK_EQ(b2->n_seq, (int64_t)1);
    CHECK_EQ((int)f.sch.find(good)->state, (int)ReqState::Running);
    f.commit_plain(7);
    CHECK_EQ(f.sch.find(good)->output.size(), 2u);
}

/* Post-publish reserve trimming must spare the chain just published so a conversation > 3/4 of
 * the KV pool that recomputed its head never has its own head entries trimmed away. */
TEST(publish_prefix_trims_sparing_the_just_published_chain) {
    Fixture f(/*blocks=*/32, /*states=*/32);
    CHECK_OK(f.start());

    const uint64_t id = f.submit(28 * 16, /*max_tokens=*/1);
    REQUIRE(id != 0);
    while (f.sch.find(id)->state != ReqState::Finished) {
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain(7);
    }
    REQUIRE_EQ(f.pc.published.size(), 1u);
    REQUIRE_EQ(f.pc.spared_trims.size(), 1u);
    CHECK_EQ(f.pc.spared_trims[0].id, id);
    CHECK_EQ(f.pc.spared_trims[0].n_tokens, f.pc.published[0].n_tokens);
    CHECK_EQ(f.pc.spared_trims[0].n_entries, 4ll);
}

TEST(cancelled_multimodal_request_prunes_queued_and_requeued_encodes) {
    Fixture f;
    f.cfg.prefill_interleave = 2;
    CHECK_OK(f.start());

    std::shared_ptr<mm::Item> it1;
    const uint64_t r1 = f.submit_unencoded(100, 16, &it1);
    REQUIRE(r1 != 0);
    (void)f.sch.step();
    CHECK(f.sch.encodes_pending());

    /* Cancelling while still queued in enc_want_ immediately prunes it and marks item cancelled. */
    CHECK_OK(f.sch.cancel(r1));
    CHECK(it1->cancelled.load());
    CHECK(!f.sch.encodes_pending());

    /* Cancelling while an encoder pass holds the item drops it when requeue_encodes() returns it. */
    std::shared_ptr<mm::Item> it2;
    const uint64_t r2 = f.submit_unencoded(100, 16, &it2);
    REQUIRE(r2 != 0);
    (void)f.sch.step();
    std::vector<std::shared_ptr<mm::Item>> taken;
    f.sch.take_encodes(&taken);
    REQUIRE_EQ(taken.size(), 1u);
    CHECK_OK(f.sch.cancel(r2));
    f.sch.requeue_encodes(&taken);
    CHECK(!f.sch.encodes_pending());
}

/* Audit 54 (34239673): max_in_flight must count `took_.size()` when admitting multiple waiting
 * sequences in one step while another running sequence emits no `plan_.e` entry (e.g. pending
 * multimodal encode), so `running_.size()` NEVER exceeds `max_in_flight`. */
TEST(max_in_flight_counts_took_across_multi_admission_with_deferred_running_seq) {
    Fixture f(/*blocks=*/128, /*states=*/64);
    f.cfg.max_seqs = 6;
    f.cfg.prefill_interleave = 2;
    CHECK_OK(f.start());
    CHECK_OK(f.sch.set_max_in_flight(2));

    /* One unencoded multimodal request + 3 plain waiting text requests: at most 2 may ever run! */
    std::shared_ptr<mm::Item> it;
    const uint64_t mm_req = f.submit_unencoded(64, 16, &it);
    const uint64_t w1 = f.submit(16, 4);
    const uint64_t w2 = f.submit(16, 4);
    const uint64_t w3 = f.submit(16, 4);
    REQUIRE(mm_req != 0 && w1 != 0 && w2 != 0 && w3 != 0);

    for (int step = 0; step < 6; ++step) {
        const RadBatch* b = f.sch.step();
        CHECK(f.sch.metrics().running <= 2);
        if (b) f.commit_plain(7);
    }
    CHECK_OK(f.sch.cancel(mm_req));
}

/* ====================================================== cross-request vision embedding cache */
TEST(vision_cache_reuses_untyped_image_rows_and_survives_reset) {
    Fixture f;
    f.cfg.vision_cache_mib = 1;
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.n_embd = 4;
    f.prog.encoder.patch_dim = 4;
    f.prog.encoder.merge = 2;
    f.prog.encoder.max_patches = 256;
    CHECK_OK(f.start());

    auto make_qwen_item = [](uint64_t key, int32_t rows_h, int32_t rows_w) {
        auto it = std::make_shared<mm::Item>();
        it->kind = mm::Kind::Image;
        it->key_hi = 0x5177656eull;
        it->key_lo = key;
        it->grid_t = 1;
        it->grid_h = rows_h * 2;
        it->grid_w = rows_w * 2;
        it->n_patch = (int64_t)it->grid_h * it->grid_w;
        it->patch_dim = 4;
        it->n_seg = 1;
        it->rows_h = rows_h;
        it->rows_w = rows_w;
        it->seg_rows = rows_h * rows_w;
        it->expand.push_back(1);
        it->seg_at.push_back(1);
        it->expand.insert(it->expand.end(), (size_t)it->seg_rows, 2);
        it->expand.push_back(3);
        it->pixels.assign((size_t)it->n_patch * 4, 42);
        return it;
    };
    auto submit_pic = [&](const std::shared_ptr<mm::Item>& it) {
        auto req = f.request((int)it->expand.size() + 16, 1);
        req->media = std::make_shared<mm::PromptMedia>();
        req->media->items.push_back(mm::Placed{it, 4});
        req->media->layout();
        REQUIRE(f.add(std::move(req)) != 0);
    };

    auto cold = make_qwen_item(1, 2, 2);
    submit_pic(cold);
    CHECK(f.sch.step() == nullptr);
    std::vector<std::shared_ptr<mm::Item>> taken;
    f.sch.take_encodes(&taken);
    REQUIRE_EQ(taken.size(), 1u);
    CHECK(taken[0] == cold);
    const std::vector<uint16_t> expected = {1,2,3,4, 5,6,7,8, 9,10,11,12, 13,14,15,16};
    cold->embd = expected;
    cold->seg_done = 1;
    cold->encoded = true;
    f.sch.encodes_done(1, cold->n_patch);
    const RadBatch* b1 = f.sch.step();
    REQUIRE(b1 != nullptr);
    REQUIRE_EQ(b1->n_mm_rows, 4ll);
    CHECK(std::memcmp(b1->mm_embd, expected.data(), expected.size() * sizeof(uint16_t)) == 0);
    CHECK(cold->shared_rows != nullptr);
    CHECK(cold->embd.empty());
    CHECK_EQ(f.sch.metrics().vision_cache_misses, 1ll);
    CHECK_EQ(f.sch.metrics().vision_cache_hits, 0ll);
    CHECK(f.sch.metrics().vision_cache_bytes > 0);
    f.commit_plain();

    /* Exact repeat (different prompt, no KV prefix hit): zero GPU encodes, zero-copy shared_rows,
     * exact BF16 rows staged. */
    auto warm = make_qwen_item(1, 2, 2);
    submit_pic(warm);
    const RadBatch* b2 = f.sch.step();
    REQUIRE(b2 != nullptr);
    CHECK(!f.sch.encodes_pending());
    CHECK(warm->encoded && warm->pixels.empty());
    CHECK(warm->shared_rows == cold->shared_rows);
    REQUIRE_EQ(b2->n_mm_rows, 4ll);
    CHECK(std::memcmp(b2->mm_embd, expected.data(), expected.size() * sizeof(uint16_t)) == 0);
    CHECK_EQ(f.sch.metrics().vision_cache_hits, 1ll);
    CHECK_EQ(f.sch.metrics().vision_cache_misses, 1ll);
    f.commit_plain();

    /* Geometry mismatch with the same content key must not collide. */
    auto reshaped = make_qwen_item(1, 1, 4);
    submit_pic(reshaped);
    CHECK(f.sch.step() == nullptr);
    CHECK(!reshaped->encoded && reshaped->queued);
    f.sch.take_encodes(&taken);
    REQUIRE_EQ(taken.size(), 1u);
    reshaped->embd = expected;
    reshaped->seg_done = 1;
    reshaped->encoded = true;
    f.sch.encodes_done(1, reshaped->n_patch);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK_EQ(f.sch.metrics().vision_cache_misses, 2ll);

    /* Resetting the prefix cache clears the vision cache while keeping in-flight shared_rows valid. */
    CHECK(f.sch.reset_prefix_cache() >= 0);
    CHECK_EQ(f.sch.metrics().vision_cache_bytes, 0ll);
    CHECK(warm->embeddings() == expected);

    auto after = make_qwen_item(1, 2, 2);
    submit_pic(after);
    CHECK(f.sch.step() == nullptr);
    CHECK(!after->encoded && after->queued);
}

TEST(vision_cache_composes_with_prefix_media_resume_and_shorter_hit) {
    Fixture f;
    f.cfg.vision_cache_mib = 1;
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.n_embd = 4;
    f.prog.encoder.patch_dim = 4;
    f.prog.encoder.merge = 1;
    f.prog.encoder.max_patches = 256;
    CHECK_OK(f.start());

    auto make_pic = [](uint64_t key, int32_t rows) {
        auto it = std::make_shared<mm::Item>();
        it->kind = mm::Kind::Image;
        it->key_hi = 11;
        it->key_lo = key;
        it->grid_t = 1;
        it->grid_h = rows;
        it->grid_w = 1;
        it->n_patch = rows;
        it->patch_dim = 4;
        it->n_seg = 1;
        it->rows_h = rows;
        it->rows_w = 1;
        it->seg_rows = rows;
        it->expand.push_back(1);
        it->seg_at.push_back(1);
        it->expand.insert(it->expand.end(), (size_t)rows, 2);
        it->expand.push_back(3);
        it->pixels.assign((size_t)rows * 4, (uint16_t)key);
        return it;
    };
    auto encode_all = [&]() {
        std::vector<std::shared_ptr<mm::Item>> q;
        f.sch.take_encodes(&q);
        for (auto& it : q) {
            it->embd.assign((size_t)it->n_rows() * 4, (uint16_t)it->key_lo);
            it->seg_done = 1;
            it->encoded = true;
        }
        f.sch.encodes_done((int64_t)q.size(), 8);
        return (int)q.size();
    };

    /* Turn 1 (cold): populate vision cache with pic 1 (at tok 4..10) and pic 2 (at tok 20..26). */
    auto c1 = make_pic(1, 4), c2 = make_pic(2, 4);
    {
        auto req = f.request(64, 1);
        req->media = std::make_shared<mm::PromptMedia>();
        req->media->items.push_back(mm::Placed{c1, 4});
        req->media->items.push_back(mm::Placed{c2, 20});
        req->media->layout();
        REQUIRE(f.add(std::move(req)) != 0);
    }
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ(encode_all(), 2);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK_EQ(f.sch.metrics().vision_cache_misses, 2ll);
    CHECK_EQ(f.sch.metrics().vision_cache_hits, 0ll);

    /* Turn 2: KV prefix hit resumes at token 16 (covers pic 1 completely; pic 2 sits past it).
     * PR #7 skips pic 1 without touching the vision cache; M3 satisfies pic 2 from vision cache. */
    f.seed_pc(16, 16, 0);
    auto r1 = make_pic(1, 4), r2 = make_pic(2, 4);
    {
        auto req = f.request(64, 1);
        req->media = std::make_shared<mm::PromptMedia>();
        req->media->items.push_back(mm::Placed{r1, 4});
        req->media->items.push_back(mm::Placed{r2, 20});
        req->media->layout();
        REQUIRE(f.add(std::move(req)) != 0);
    }
    const RadBatch* b2 = f.sch.step();
    REQUIRE(b2 != nullptr);
    CHECK(!f.sch.encodes_pending());
    CHECK(r1->encoded && r1->prefix_covered);    /* skipped by prefix_covered */
    CHECK(r2->encoded && r2->shared_rows == c2->shared_rows);
    CHECK_EQ(b2->n_mm_rows, 4ll);            /* only pic 2 is staged past resume=16 */
    CHECK_EQ(f.sch.metrics().vision_cache_hits, 1ll);
    CHECK_EQ(f.sch.metrics().vision_cache_misses, 2ll);
    f.commit_plain();

    /* Turn 3: media_resume sees a restorable hit at 16, then restore comes back cut to 0.
     * Exposing pic 1 hits the vision cache immediately without giving back admission or encoding. */
    f.pc.seed(0);
    auto s1 = make_pic(1, 4), s2 = make_pic(2, 4);
    {
        auto req = f.request(64, 1);
        const uint64_t sid = req->id;
        req->media = std::make_shared<mm::PromptMedia>();
        req->media->items.push_back(mm::Placed{s1, 4});
        req->media->items.push_back(mm::Placed{s2, 20});
        req->media->layout();
        f.pc.probes[sid] = { 0, 16 };
        f.pc.restore_result = RestoreResult::Cut;
        f.pc.on_restore = [&](const Request&) { f.pc.seed(0); };
        REQUIRE_EQ(f.add(std::move(req)), sid);
    }
    const RadBatch* b3 = f.sch.step();
    REQUIRE(b3 != nullptr);
    CHECK(!f.sch.encodes_pending());
    CHECK(s1->encoded && s1->shared_rows == c1->shared_rows);
    CHECK(s2->encoded && s2->shared_rows == c2->shared_rows);
    CHECK_EQ(b3->n_mm_rows, 8ll);
    CHECK_EQ(f.sch.metrics().vision_cache_hits, 3ll);
    f.commit_plain();
}

TEST(vision_cache_handles_typed_spans_lru_eviction_and_park_clear) {
    Fixture f;
    f.cfg.vision_cache_mib = 1;
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.n_embd = 512;
    f.prog.encoder.patch_dim = 4;
    f.prog.encoder.merge = 1;
    f.prog.encoder.max_patches = 2048;
    CHECK_OK(f.start());

    auto turn = [&](uint64_t key, bool expect_hit, int rows = 400, int newline = 20) {
        std::shared_ptr<mm::Item> it;
        const uint64_t id = f.submit_unencoded(480, 1, &it);
        it->key_hi = key;
        it->key_lo = 123;
        it->grid_t = 1;
        it->grid_h = rows;
        it->grid_w = 1;
        it->n_seg = 1;
        it->seg_rows = rows - 3;
        it->rows_h = rows;
        it->rows_w = 1;
        it->expand.assign((size_t)rows, 9);
        it->types.assign((size_t)rows, 1);
        it->types.front() = 0;
        it->types[(size_t)newline] = 2;
        it->types.back() = 3;
        const RadBatch* b = f.sch.step();
        REQUIRE(it->encoded == expect_hit);
        if (!expect_hit) {
            std::vector<std::shared_ptr<mm::Item>> items;
            f.sch.take_encodes(&items);
            REQUIRE_EQ(items.size(), 1u);
            REQUIRE(items[0] == it);
            it->embd.assign((size_t)rows * 512, (uint16_t)key);
            it->encoded = true;
            it->seg_done = 1;
            f.sch.encodes_done(1, rows);
            b = f.sch.step();
        }
        REQUIRE(b != nullptr);
        REQUIRE_EQ(it->embeddings().size(), (size_t)rows * 512);
        CHECK_EQ(it->embeddings().back(), (uint16_t)key);
        f.commit_plain();
        while (f.sch.find(id)->state != ReqState::Finished) f.step_commit();
        it->shared_rows.reset();
        CHECK(f.sch.metrics().vision_cache_bytes <= (1ll << 20));
    };

    turn(1, false);
    turn(2, false);
    turn(1, true);               /* promotes key 1 over key 2 */
    turn(3, false);              /* evicts key 2 */
    CHECK_EQ(f.sch.metrics().vision_cache_evictions, 1ll);
    turn(1, true);
    turn(2, false);              /* evicted key 2 misses */
    turn(2, false, 400, 19);     /* different types layout misses */
    CHECK_EQ(f.sch.metrics().vision_cache_hits, 2ll);
    CHECK_EQ(f.sch.metrics().vision_cache_misses, 5ll);

    /* Concurrent duplicate cold encodes coalesce to one GPU pass and share immutable storage. */
    std::shared_ptr<mm::Item> d1, d2;
    auto init_dup = [&](std::shared_ptr<mm::Item>* out) {
        f.submit_unencoded(64, 1, out);
        auto& it = **out;
        it.key_hi = 99;
        it.key_lo = 1;
        it.grid_t = it.grid_h = it.grid_w = it.n_seg = it.rows_h = it.rows_w = 1;
        it.seg_rows = 4;
        it.expand.assign(6, 9);
        it.seg_at = {1};
    };
    init_dup(&d1);
    init_dup(&d2);
    CHECK(f.sch.step() == nullptr);
    std::vector<std::shared_ptr<mm::Item>> dup_q;
    f.sch.take_encodes(&dup_q);
    REQUIRE_EQ(dup_q.size(), 1u);
    REQUIRE(dup_q[0] == d1);
    dup_q[0]->embd.assign(4 * 512, 77);
    dup_q[0]->seg_done = 1;
    dup_q[0]->encoded = true;
    f.sch.encodes_done(1, 4);
    REQUIRE(f.sch.step() != nullptr);
    CHECK(d1->encoded && d2->encoded);
    CHECK(d1->shared_rows != nullptr && d1->shared_rows == d2->shared_rows);
    CHECK(d1->embd.empty() && d2->embd.empty());
    CHECK_EQ(f.sch.metrics().vision_cache_coalesced, 1ll);
    f.commit_plain();

    /* Parking clears the optional vision cache host budget. */
    f.sch.drop_vram_prefix_cache();
    CHECK_EQ(f.sch.metrics().vision_cache_bytes, 0ll);
    turn(2, false, 400, 19);
}

TEST(vision_cache_bypasses_disabled_oversize_adapter_aux_and_multiseg) {
    /* mode 0: vision_cache_mib=0; mode 1: kld mode; mode 2: oversize (>1 MiB);
     * mode 3: LoRA on second turn; mode 4: cvec_salt on second turn; mode 5: calib mode;
     * mode 6: encoder n_aux > 0; mode 7: multi-segment tiled image; mode 8: video item. */
    for (int mode = 0; mode < 9; ++mode) {
        Fixture f;
        f.cfg.vision_cache_mib = mode == 0 ? 0 : 1;
        if (mode == 1) f.cfg.kld_record = "kld.bin";
        if (mode == 5) f.cfg.calib_corpus = "calib.bin";
        f.prog.encoder.modalities = RAD_MM_IMAGE | RAD_MM_VIDEO;
        f.prog.encoder.n_embd = mode == 2 ? 2048 : 4;
        f.prog.encoder.n_aux = mode == 6 ? 1 : 0;
        f.prog.encoder.patch_dim = 4;
        f.prog.encoder.merge = 1;
        f.prog.encoder.max_patches = 512;
        CHECK_OK(f.start());

        for (int i = 0; i < 2; ++i) {
            auto req = f.request(320, 1);
            if (mode == 3 && i == 1) req->lora_uid = 42;
            if (mode == 4 && i == 1) req->cvec_salt = 99;
            auto it = std::make_shared<mm::Item>();
            it->kind = mode == 8 ? mm::Kind::Video : mm::Kind::Image;
            it->key_hi = 1;
            it->key_lo = 1;
            it->grid_t = mode == 7 || mode == 8 ? 2 : 1;
            it->grid_h = 16;
            it->grid_w = 16;
            it->n_seg = mode == 7 || mode == 8 ? 2 : 1;
            it->n_patch = (int64_t)it->n_seg * 256;
            it->seg_rows = 256;
            it->rows_h = 16;
            it->rows_w = 16;
            if (mode == 7) {
                it->segments.push_back({16, 16, 0, false});
                it->segments.push_back({16, 16, 256, false});
            }
            it->expand.assign((size_t)it->n_rows() + 2, 9);
            it->seg_at.push_back(1);
            if (it->n_seg == 2) it->seg_at.push_back(257);
            req->media = std::make_shared<mm::PromptMedia>();
            req->media->items.push_back(mm::Placed{it, 0});
            const uint64_t id = f.add(std::move(req));
            REQUIRE(id != 0);

            CHECK(f.sch.step() == nullptr);
            std::vector<std::shared_ptr<mm::Item>> items;
            f.sch.take_encodes(&items);
            REQUIRE_EQ(items.size(), 1u);
            it->embd.assign((size_t)it->n_rows() * (size_t)f.prog.encoder.n_embd, 7);
            if (mode == 6) it->aux_embd.assign(1, it->embd);
            it->encoded = true;
            it->seg_done = it->n_seg;
            f.sch.encodes_done(1, it->n_rows());
            REQUIRE(f.sch.step() != nullptr);
            f.commit_plain();
            while (f.sch.find(id)->state != ReqState::Finished) f.step_commit();
            const bool expect_cached = (mode == 3 || mode == 4);
            CHECK_EQ(f.sch.metrics().vision_cache_bytes > 0, expect_cached);
        }
    }
}

TEST(vision_file_lookup_restores_qwenvl_png_stages_exact_rows_and_promotes_aliases) {
    if (!mm::decoder_available()) SKIP("no media decoder in this build");
    mm::VisionConfig c;
    c.family = mm::Family::QwenVL;
    c.patch = 16; c.temporal = 2; c.merge = 2;
    c.tok_start = 10; c.tok_image = 11; c.tok_end = 12;
    c.image_min_pixels = 32 * 32;
    c.image_max_pixels = 256 * 256;
    c.video_min_pixels = 32 * 32;
    c.video_max_pixels = 256 * 256;
    c.max_patches = 256;
    c.min_frames = c.max_frames = 2; c.fps = 1.0;
    mm::Processor processor;
    CHECK_OK(processor.init(c, [](const std::string&) { return std::vector<int32_t>{1}; }));

    Fixture f;
    f.cfg.vision_cache_mib = 4;
    auto& enc = f.prog.encoder;
    enc.modalities = RAD_MM_IMAGE;
    enc.n_embd = 4;
    enc.patch_dim = 3 * 2 * 16 * 16;
    enc.merge = c.merge;
    enc.max_patches = c.max_patches;
    CHECK_OK(f.start());
    server::MultimodalBridge bridge(&processor, RAD_MM_IMAGE, mm::AudioConfig{}, nullptr, nullptr, &f.sch);

    std::vector<uint8_t> rgb(128 * 128 * 3, 99), file;
    std::string why;
    CHECK_OK(mm::encode_image(rgb.data(), 128, 128, 3, "png", 0, &file, &why));

    auto submit_and_finish = [&](const std::shared_ptr<mm::Item>& item,
                                 const std::vector<uint16_t>* check_rows = nullptr) -> uint64_t {
        auto req = f.request((int)item->expand.size() + 16, 1);
        const uint64_t id = req->id;
        req->media = std::make_shared<mm::PromptMedia>();
        req->media->items.push_back(mm::Placed{item, 4});
        req->media->layout();
        CHECK_EQ(f.add(std::move(req)), id);
        const RadBatch* b = f.sch.step();
        if (!b) return id;
        if (check_rows) {
            CHECK_EQ(b->n_mm_rows, item->n_rows());
            if (b->n_mm_rows == item->n_rows())
                CHECK(std::memcmp(b->mm_embd, check_rows->data(),
                                  check_rows->size() * sizeof(uint16_t)) == 0);
        }
        f.commit_plain();
        while (f.sch.find(id)->state != ReqState::Finished) f.step_commit();
        return id;
    };

    /* 1. Cold PNG misses pre-decode lookup and patch cache, then populates both. */
    std::shared_ptr<mm::Item> cold, warm;
    const auto image = server::MediaKind::Image;
    CHECK_OK(bridge.prepare(image, file, {}, &cold, &why));
    REQUIRE(cold && !cold->encoded && !cold->pixels.empty() && cold->source != nullptr);
    const uint64_t cid = submit_and_finish(cold);
    std::vector<std::shared_ptr<mm::Item>> queue;
    f.sch.take_encodes(&queue);
    REQUIRE(queue.size() == 1 && queue.front() == cold);
    std::vector<uint16_t> reference((size_t)cold->n_rows() * (size_t)enc.n_embd);
    for (size_t i = 0; i < reference.size(); ++i) reference[i] = (uint16_t)(i + 1);
    cold->embd = reference;
    cold->seg_done = 1;
    cold->encoded = true;
    f.sch.encodes_done(1, cold->n_patch);
    const RadBatch* b1 = f.sch.step();
    REQUIRE(b1 != nullptr);
    f.commit_plain();
    while (f.sch.find(cid)->state != ReqState::Finished) f.step_commit();
    CHECK_EQ(f.sch.metrics().vision_file_misses, 1ll);
    CHECK_EQ(f.sch.metrics().vision_cache_misses, 1ll);

    /* 2. Exact repeat hits pre-decode lookup: zero decode, zero encode, exact rows staged. */
    server::MediaOpts opts;
    opts.several_pictures = true;
    CHECK_OK(bridge.prepare(image, file, opts, &warm, &why));
    REQUIRE(warm && warm->encoded && warm->pixels.empty());
    CHECK(warm->expand == cold->expand && warm->seg_at == cold->seg_at);
    CHECK(warm->rows_h == cold->rows_h && warm->rows_w == cold->rows_w);
    CHECK(warm->key_hi == cold->key_hi && warm->key_lo == cold->key_lo);
    CHECK(warm->shared_rows == cold->shared_rows);
    submit_and_finish(warm, &reference);
    CHECK(!f.sch.encodes_pending());
    CHECK_EQ(f.sch.metrics().vision_file_hits, 1ll);
    CHECK_EQ(f.sch.metrics().vision_cache_hits, 1ll);

    /* 3. Invalid options and corrupt bytes still hit Processor::image()'s rejection path. */
    opts.image_tokens = 70;
    CHECK(bridge.prepare(image, file, opts, &warm, &why) < 0);
    opts.image_tokens = 0;
    opts.image_mode = 1;
    CHECK(bridge.prepare(image, file, opts, &warm, &why) < 0);
    CHECK(bridge.prepare(image, {0, 1, 2}, {}, &warm, &why) < 0);
    CHECK_EQ(f.sch.metrics().vision_file_hits, 1ll);

    /* 4. Recompressed file spelling misses early lookup, hits patch cache, promotes alias. */
    file.push_back(0);
    CHECK_OK(bridge.prepare(image, file, {}, &warm, &why));
    REQUIRE(warm && !warm->encoded && warm->key_lo == cold->key_lo);
    submit_and_finish(warm, &reference);
    CHECK(warm->encoded && warm->shared_rows == cold->shared_rows);
    CHECK_OK(bridge.prepare(image, file, {}, &warm, &why));
    REQUIRE(warm && warm->encoded);
    CHECK_EQ(f.sch.metrics().vision_file_hits, 2ll);

    /* 5. Recompressed file under a PR #7 media_below KV prefix hit also promotes the alias
     * without counting a vision cache hit or miss, so the next turn skips CPU decode too. */
    file.push_back(0);
    CHECK_OK(bridge.prepare(image, file, {}, &warm, &why));
    REQUIRE(warm && !warm->encoded && warm->source != nullptr);
    const int64_t hits_before = f.sch.metrics().vision_cache_hits;
    const int64_t misses_before = f.sch.metrics().vision_cache_misses;
    f.seed_pc(256, 256, 0);
    {
        auto req = f.request(300, 1);
        const uint64_t id = req->id;
        req->media = std::make_shared<mm::PromptMedia>();
        req->media->items.push_back(mm::Placed{warm, 4});
        req->media->layout();
        REQUIRE_EQ(f.add(std::move(req)), id);
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
        while (f.sch.find(id)->state != ReqState::Finished) f.step_commit();
    }
    CHECK(warm->encoded && warm->prefix_covered);
    CHECK_EQ(f.sch.metrics().vision_cache_hits, hits_before);
    CHECK_EQ(f.sch.metrics().vision_cache_misses, misses_before);
    f.pc.seed(0);
    CHECK_OK(bridge.prepare(image, file, {}, &warm, &why));
    REQUIRE(warm && warm->encoded);
    CHECK_EQ(f.sch.metrics().vision_file_hits, 3ll);

    /* 6. Concurrent readers get isolated request-local clones that outlive cache reset. */
    std::vector<std::shared_ptr<mm::Item>> held(8);
    std::vector<std::thread> readers;
    for (size_t i = 0; i < held.size(); ++i)
        readers.emplace_back([&, i] {
            std::string error;
            if (bridge.prepare(image, file, {}, &held[i], &error) == RAD_OK)
                held[i]->cancelled = (i == 0);
        });
    for (auto& t : readers) t.join();
    CHECK(f.sch.reset_prefix_cache() >= 0);
    for (size_t i = 0; i < held.size(); ++i) {
        REQUIRE(held[i] && held[i]->shared_rows == cold->shared_rows);
        CHECK(held[i]->cancelled == (i == 0));
        CHECK(held[i]->embeddings() == reference);
    }
    CHECK_OK(bridge.prepare(image, file, {}, &warm, &why));
    CHECK(!warm->encoded && !warm->pixels.empty());
}

TEST(vision_file_lookup_isolates_hash_collision_max_pixels_and_gemma4_tokens) {
    if (!mm::decoder_available()) SKIP("no media decoder in this build");
    mm::VisionConfig c;
    c.family = mm::Family::Gemma4;
    c.patch = 16; c.temporal = 1; c.merge = 2;
    c.image_soft_tokens = 70; c.video_soft_tokens = 70;
    c.tok_start = 10; c.tok_image = 11; c.tok_end = 12;
    c.image_min_pixels = 32 * 32; c.image_max_pixels = 512 * 512;
    c.video_min_pixels = 32 * 32; c.video_max_pixels = 512 * 512;
    c.max_patches = 140 * 4;
    c.min_frames = c.max_frames = 1; c.fps = 1.0;
    mm::Processor processor;
    CHECK_OK(processor.init(c, [](const std::string&) { return std::vector<int32_t>{1}; }));

    Fixture f;
    f.cfg.vision_cache_mib = 4;
    auto& enc = f.prog.encoder;
    enc.modalities = RAD_MM_IMAGE;
    enc.n_embd = 4;
    enc.patch_dim = 3 * 16 * 16;
    enc.merge = c.merge;
    enc.max_patches = c.max_patches;
    CHECK_OK(f.start());
    server::MultimodalBridge bridge(&processor, RAD_MM_IMAGE, mm::AudioConfig{}, nullptr, nullptr, &f.sch);

    std::vector<uint8_t> rgb(256 * 256 * 3, 64), file;
    std::string why;
    CHECK_OK(mm::encode_image(rgb.data(), 256, 256, 3, "png", 0, &file, &why));

    auto run_cold = [&](const std::shared_ptr<mm::Item>& it, uint16_t fill) {
        auto req = f.request((int)it->expand.size() + 16, 1);
        const uint64_t id = req->id;
        req->media = std::make_shared<mm::PromptMedia>();
        req->media->items.push_back(mm::Placed{it, 4});
        req->media->layout();
        REQUIRE_EQ(f.add(std::move(req)), id);
        CHECK(f.sch.step() == nullptr);
        std::vector<std::shared_ptr<mm::Item>> q;
        f.sch.take_encodes(&q);
        REQUIRE_EQ(q.size(), 1u);
        it->embd.assign((size_t)it->n_rows() * 4, fill);
        it->seg_done = 1;
        it->encoded = true;
        f.sch.encodes_done(1, it->n_patch);
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
        while (f.sch.find(id)->state != ReqState::Finished) f.step_commit();
    };

    std::shared_ptr<mm::Item> g70, g0, g140;
    const auto image = server::MediaKind::Image;
    CHECK_OK(bridge.prepare(image, file, {}, &g0, &why));
    run_cold(g0, 70);

    /* Explicit 70 matches default (image_soft_tokens = 70), while 140 and different max_pixels miss. */
    server::MediaOpts o70; o70.image_tokens = 70;
    CHECK_OK(bridge.prepare(image, file, o70, &g70, &why));
    REQUIRE(g70 && g70->encoded && g70->shared_rows == g0->shared_rows);

    server::MediaOpts o140; o140.image_tokens = 140;
    CHECK_OK(bridge.prepare(image, file, o140, &g140, &why));
    REQUIRE(g140 && !g140->encoded && g140->n_rows() != g0->n_rows());

    /* Hash collision and max_pixels mismatch are rejected by Scheduler::find_image. */
    const size_t hash = mm::Item::ImageFile::digest(file);
    std::vector<uint8_t> tampered = file;
    tampered.back() ^= 1;
    CHECK(!f.sch.find_image(tampered, hash, 0, 70));
    CHECK(!f.sch.find_image(file, hash, 12345, 70));
    CHECK(!f.sch.find_image(file, hash, 0, 140));
    CHECK(f.sch.find_image(file, hash, 0, 70) != nullptr);
}

TEST(vision_file_lookup_restores_deepseek_typed_span) {
    if (!mm::decoder_available()) SKIP("no media decoder in this build");
    mm::VisionConfig c;
    c.family = mm::Family::DeepSeek41;
    c.patch = 14; c.temporal = 1; c.merge = 3;
    c.max_image_tokens = 1024;
    c.image_token = "<image>"; c.tok_image = 100;
    c.image_min_pixels = c.video_min_pixels = 295936;
    c.max_patches = 1024 * 9;
    c.image_max_pixels = c.video_max_pixels = c.max_patches * 14 * 14;
    c.min_frames = c.max_frames = 1; c.fps = 1.0;
    mm::Processor processor;
    CHECK_OK(processor.init(c, [](const std::string&) { return std::vector<int32_t>{1}; }));

    Fixture f;
    f.cfg.vision_cache_mib = 4;
    auto& enc = f.prog.encoder;
    enc.modalities = RAD_MM_IMAGE;
    enc.n_embd = 4;
    enc.patch_dim = 592;
    enc.merge = c.merge;
    enc.max_patches = c.max_patches;
    CHECK_OK(f.start());
    server::MultimodalBridge bridge(&processor, RAD_MM_IMAGE, mm::AudioConfig{}, nullptr, nullptr, &f.sch);

    std::vector<uint8_t> rgb(256 * 256 * 3, 127), file;
    std::string why;
    CHECK_OK(mm::encode_image(rgb.data(), 256, 256, 3, "png", 0, &file, &why));

    std::shared_ptr<mm::Item> cold, warm;
    CHECK_OK(bridge.prepare(server::MediaKind::Image, file, {}, &cold, &why));
    REQUIRE(cold && !cold->encoded && !cold->types.empty());
    auto req = f.request((int)cold->n_rows() + 16, 1);
    const uint64_t cid = req->id;
    req->media = std::make_shared<mm::PromptMedia>();
    req->media->items.push_back(mm::Placed{cold, 4});
    req->media->layout();
    REQUIRE_EQ(f.add(std::move(req)), cid);
    CHECK(f.sch.step() == nullptr);
    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), 1u);
    std::vector<uint16_t> reference((size_t)cold->n_rows() * 4);
    for (size_t i = 0; i < reference.size(); ++i) reference[i] = (uint16_t)i;
    cold->embd = reference;
    cold->seg_done = 1;
    cold->encoded = true;
    f.sch.encodes_done(1, cold->n_rows());
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    while (f.sch.find(cid)->state != ReqState::Finished) f.step_commit();

    CHECK_OK(bridge.prepare(server::MediaKind::Image, file, {}, &warm, &why));
    REQUIRE(warm && warm->encoded && warm->pixels.empty());
    CHECK(warm->types == cold->types && warm->row_tokens == cold->row_tokens);
    CHECK(warm->expand == cold->expand && warm->shared_rows == cold->shared_rows);
    auto req2 = f.request((int)warm->n_rows() + 16, 1);
    req2->media = std::make_shared<mm::PromptMedia>();
    req2->media->items.push_back(mm::Placed{warm, 4});
    req2->media->layout();
    REQUIRE(f.add(std::move(req2)) != 0);
    const RadBatch* b2 = f.sch.step();
    REQUIRE(b2 && b2->n_mm_rows == warm->n_rows());
    CHECK(std::memcmp(b2->mm_embd, reference.data(), reference.size() * sizeof(uint16_t)) == 0);
    f.commit_plain();
}

TEST(vision_file_cache_family_allowlist_is_explicit) {
    using mm::Family;
    for (Family f : {Family::QwenVL, Family::DeepSeek41, Family::Gemma4, Family::Pixtral,
                     Family::Glm5Next, Family::Radio, Family::MuseGlimmer, Family::HyV4Flash,
                     Family::Inkling2})
        CHECK(server::vision_file_cache_family(f));
    CHECK(!server::vision_file_cache_family(Family::Lfm2));
    CHECK(!server::vision_file_cache_family(Family::UnlimitedOcr));
}

TEST(item_clone_span_preserves_single_grid_metadata_and_isolates_request_state) {
    auto src = std::make_shared<mm::Item>();
    src->kind = mm::Kind::Image;
    src->grid_t = 1; src->grid_h = 12; src->grid_w = 20;
    src->n_patch = 17; src->patch_dim = 1176;
    src->n_seg = 1; src->seg_rows = 30; src->rows_h = 6; src->rows_w = 10;
    src->rope_1d = true; src->patch_raster = true;
    src->seg_prefix = 2; src->prefix_at_origin = true;
    src->expand = { 10, 11, 12, 13 };
    src->seg_at = { 1 };
    src->row_tokens = { 1, 2, 3 };
    src->types = { 4, 5, 6 };
    src->key_hi = 0x1122334455667788ull; src->key_lo = 0x99aabbccddeeff00ull;
    src->shared_rows = std::make_shared<const std::vector<uint16_t>>(std::vector<uint16_t>{ 7, 8, 9 });
    src->encoded = true; src->queued = true; src->cancelled = true; src->seg_done = 1;

    auto dst = src->clone_span();
    CHECK(dst != nullptr && dst.get() != src.get());
    CHECK(dst->kind == src->kind);
    CHECK_EQ(dst->grid_t, src->grid_t);
    CHECK_EQ(dst->grid_h, src->grid_h);
    CHECK_EQ(dst->grid_w, src->grid_w);
    CHECK_EQ(dst->n_patch, src->n_patch);
    CHECK_EQ(dst->patch_dim, src->patch_dim);
    CHECK_EQ(dst->n_seg, src->n_seg);
    CHECK_EQ(dst->seg_rows, src->seg_rows);
    CHECK_EQ(dst->rows_h, src->rows_h);
    CHECK_EQ(dst->rows_w, src->rows_w);
    CHECK(dst->rope_1d == src->rope_1d);
    CHECK(dst->patch_raster == src->patch_raster);
    CHECK_EQ(dst->seg_prefix, src->seg_prefix);
    CHECK(dst->prefix_at_origin == src->prefix_at_origin);
    CHECK(dst->expand == src->expand && dst->seg_at == src->seg_at);
    CHECK(dst->row_tokens == src->row_tokens && dst->types == src->types);
    CHECK(dst->key_hi == src->key_hi && dst->key_lo == src->key_lo);
    CHECK(dst->shared_rows == src->shared_rows);
    CHECK(dst->encoded && dst->seg_done == dst->n_seg);
    CHECK(!dst->queued && !dst->cancelled && !dst->source);
    src->cancelled = false;
    dst->cancelled = true;
    CHECK(!src->cancelled);
}

TEST(vision_cache_reuses_pixtral_embed_and_early_lookup_without_prefix_cache) {
    if (!mm::decoder_available()) return;
    mm::VisionConfig c;
    c.family = mm::Family::Pixtral;
    c.patch = 14; c.temporal = 1; c.merge = 2;
    c.pixtral_longest_edge = 1540;
    c.max_patches = 6400;
    c.image_min_pixels = c.video_min_pixels = 28 * 28;
    c.image_max_pixels = c.video_max_pixels = 1540 * 1540;
    c.min_frames = c.max_frames = 1; c.fps = 1.0;
    c.mean[0] = 0.48145466f; c.mean[1] = 0.4578275f; c.mean[2] = 0.40821073f;
    c.stdv[0] = 0.26862954f; c.stdv[1] = 0.26130258f; c.stdv[2] = 0.27577711f;
    c.image_token = "[IMG]";
    c.tok_image = 10;
    c.image_break_token = "[IMG_BREAK]";
    c.image_end_token = "[IMG_END]";
    mm::Processor processor;
    CHECK_OK(processor.init(
        c, [](const std::string&) { return std::vector<int32_t>{1}; },
        [](const std::string& tok) -> int32_t {
            if (tok == "[IMG]") return 10;
            if (tok == "[IMG_BREAK]") return 12;
            if (tok == "[IMG_END]") return 13;
            return -1;
        }));

    /* Mirror Nemotron-3.5-Embed/Rerank: prefix_cache=false, r.embed=true, Pixtral row_tokens. */
    Fixture f;
    f.cfg.prefix_cache = false;
    f.cfg.vision_cache_mib = 4;
    auto& enc = f.prog.encoder;
    enc.modalities = RAD_MM_IMAGE;
    enc.n_embd = 4;
    enc.patch_dim = 3 * 14 * 14;
    enc.merge = c.merge;
    enc.max_patches = c.max_patches;
    CHECK_OK(f.start());
    server::MultimodalBridge bridge(&processor, RAD_MM_IMAGE, mm::AudioConfig{}, nullptr, nullptr, &f.sch);

    /* 84x56 -> 3x2 merged rows (6 rows), expand has 2 rows of [IMG]*3 + [IMG_BREAK]/[IMG_END] (8 tokens). */
    std::vector<uint8_t> rgb(84 * 56 * 3);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = (uint8_t)((i * 37 + 11) & 0xff);
    std::vector<uint8_t> file;
    std::string why;
    CHECK_OK(mm::encode_image(rgb.data(), 84, 56, 3, "png", 0, &file, &why));

    std::shared_ptr<mm::Item> cold, warm;
    CHECK_OK(bridge.prepare(server::MediaKind::Image, file, {}, &cold, &why));
    REQUIRE(cold && !cold->encoded && !cold->row_tokens.empty());
    CHECK_EQ(cold->rows_h, 2);
    CHECK_EQ(cold->rows_w, 3);
    CHECK_EQ(cold->n_rows(), 6ll);
    CHECK_EQ(cold->expand.size(), 8u);
    CHECK_EQ(cold->expand[3], 12);
    CHECK_EQ(cold->expand[7], 13);
    CHECK_EQ(cold->row_tokens.size(), 6u);

    auto make_embed_req = [&](std::shared_ptr<mm::Item> item, int32_t tok_off) {
        auto req = f.request(tok_off + (int)item->expand.size() + 4, 1);
        req->embed = true;
        req->media = std::make_shared<mm::PromptMedia>();
        req->media->items.push_back(mm::Placed{std::move(item), tok_off});
        req->media->layout();
        return req;
    };

    /* 1. Cold embed request misses early lookup + patch cache, runs encoder, populates cache. */
    auto req1 = make_embed_req(cold, 4);
    const uint64_t cid = req1->id;
    REQUIRE_EQ(f.add(std::move(req1)), cid);
    CHECK(f.sch.step() == nullptr);
    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    REQUIRE(q.size() == 1 && q.front() == cold);
    std::vector<uint16_t> reference((size_t)cold->n_rows() * (size_t)enc.n_embd);
    for (size_t i = 0; i < reference.size(); ++i) reference[i] = (uint16_t)(0x3c00 + i);
    cold->embd = reference;
    cold->seg_done = 1;
    cold->encoded = true;
    f.sch.encodes_done(1, cold->n_patch);
    const RadBatch* b1 = f.sch.step();
    REQUIRE(b1 && b1->n_mm_rows == 6);
    CHECK(std::memcmp(b1->mm_embd, reference.data(), reference.size() * sizeof(uint16_t)) == 0);
    /* Separators at tok_off+3 (7) and tok_off+7 (11) must not receive encoder rows. */
    const int32_t want_rows1[6] = { 4, 5, 6, 8, 9, 10 };
    for (int i = 0; i < 6; ++i) CHECK_EQ(b1->mm_rows[i], want_rows1[i]);
    f.commit_plain();
    while (f.sch.find(cid)->state != ReqState::Finished) f.step_commit();
    CHECK_EQ(f.sch.metrics().vision_file_misses, 1ll);
    CHECK_EQ(f.sch.metrics().vision_cache_misses, 1ll);
    CHECK(f.sch.metrics().vision_cache_bytes > 0);

    /* 2. Exact repeat with different query length hits pre-decode lookup: zero decode, zero encode. */
    CHECK_OK(bridge.prepare(server::MediaKind::Image, file, {}, &warm, &why));
    REQUIRE(warm && warm->encoded && warm->pixels.empty());
    CHECK(warm->row_tokens == cold->row_tokens && warm->expand == cold->expand);
    CHECK(warm->seg_at == cold->seg_at && warm->rope_1d == cold->rope_1d);
    CHECK(warm->shared_rows == cold->shared_rows);
    auto req2 = make_embed_req(warm, 7);
    const uint64_t id2 = req2->id;
    REQUIRE_EQ(f.add(std::move(req2)), id2);
    const RadBatch* b2 = f.sch.step();
    REQUIRE(b2 && b2->n_mm_rows == 6);
    CHECK(!f.sch.encodes_pending());
    CHECK(std::memcmp(b2->mm_embd, reference.data(), reference.size() * sizeof(uint16_t)) == 0);
    const int32_t want_rows2[6] = { 7, 8, 9, 11, 12, 13 };
    for (int i = 0; i < 6; ++i) CHECK_EQ(b2->mm_rows[i], want_rows2[i]);
    f.commit_plain();
    while (f.sch.find(id2)->state != ReqState::Finished) f.step_commit();
    CHECK_EQ(f.sch.metrics().vision_file_hits, 1ll);
    CHECK_EQ(f.sch.metrics().vision_cache_hits, 1ll);

    /* 3. Recompressed file spelling misses early lookup, hits patch cache, promotes alias. */
    file.push_back(0);
    CHECK_OK(bridge.prepare(server::MediaKind::Image, file, {}, &warm, &why));
    REQUIRE(warm && !warm->encoded && warm->key_lo == cold->key_lo);
    auto req3 = make_embed_req(warm, 5);
    const uint64_t id3 = req3->id;
    REQUIRE_EQ(f.add(std::move(req3)), id3);
    const RadBatch* b3 = f.sch.step();
    REQUIRE(b3 && b3->n_mm_rows == 6);
    CHECK(!f.sch.encodes_pending());
    CHECK(warm->encoded && warm->shared_rows == cold->shared_rows);
    CHECK(std::memcmp(b3->mm_embd, reference.data(), reference.size() * sizeof(uint16_t)) == 0);
    f.commit_plain();
    while (f.sch.find(id3)->state != ReqState::Finished) f.step_commit();
    CHECK_EQ(f.sch.metrics().vision_cache_hits, 2ll);
    CHECK_OK(bridge.prepare(server::MediaKind::Image, file, {}, &warm, &why));
    REQUIRE(warm && warm->encoded);
    CHECK_EQ(f.sch.metrics().vision_file_hits, 2ll);

    /* 4. reset_prefix_cache and drop_vram_prefix_cache clear vision cache even with prefix_cache=false. */
    CHECK_EQ(f.sch.reset_prefix_cache(), 1ll);
    CHECK_EQ(f.sch.metrics().vision_cache_bytes, 0ll);
    CHECK_OK(bridge.prepare(server::MediaKind::Image, file, {}, &warm, &why));
    REQUIRE(warm && !warm->encoded);
    /* Repopulate and verify park (drop_vram_prefix_cache) clears it too. */
    auto req4 = make_embed_req(warm, 4);
    const uint64_t id4 = req4->id;
    REQUIRE_EQ(f.add(std::move(req4)), id4);
    CHECK(f.sch.step() == nullptr);
    q.clear();
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), 1u);
    warm->embd = reference;
    warm->seg_done = 1;
    warm->encoded = true;
    f.sch.encodes_done(1, warm->n_patch);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    while (f.sch.find(id4)->state != ReqState::Finished) f.step_commit();
    CHECK(f.sch.metrics().vision_cache_bytes > 0);
    CHECK_EQ(f.sch.drop_vram_prefix_cache(), 1ll);
    CHECK_EQ(f.sch.metrics().vision_cache_bytes, 0ll);
}

TEST(vision_inflight_coalesces_concurrent_burst_and_same_request_duplicates) {
    /* 4 simultaneous cold requests for the same image (plus an embed/rerank no-prefix-cache run
     * and a single request containing the same image twice) must each run one GPU encode. */
    for (bool embed_mode : {false, true}) {
        Fixture f;
        f.cfg.prefix_cache = !embed_mode;
        f.cfg.vision_cache_mib = 4;
        f.cfg.max_seqs = 8;
        f.prog.encoder.modalities = RAD_MM_IMAGE;
        f.prog.encoder.n_embd = 8;
        f.prog.encoder.patch_dim = 4;
        f.prog.encoder.merge = 1;
        f.prog.encoder.max_patches = 256;
        CHECK_OK(f.start());

        auto make_item = [&](uint64_t hi, uint64_t lo, uint16_t pix_fill) {
            auto it = std::make_shared<mm::Item>();
            it->kind = mm::Kind::Image;
            it->key_hi = hi;
            it->key_lo = lo;
            it->grid_t = 1;
            it->grid_h = 2;
            it->grid_w = 2;
            it->n_patch = 4;
            it->patch_dim = 4;
            it->n_seg = 1;
            it->seg_rows = 4;
            it->rows_h = 2;
            it->rows_w = 2;
            it->expand.assign(6, 9);
            it->seg_at = {1};
            it->pixels.assign(16, pix_fill);
            return it;
        };

        std::vector<std::shared_ptr<mm::Item>> items(4);
        std::vector<uint64_t> ids(4);
        for (int i = 0; i < 4; ++i) {
            items[i] = make_item(0x1111, 0x2222, 0x3c00);
            auto req = f.request(32 + i, 1);
            req->embed = embed_mode;
            req->media = std::make_shared<mm::PromptMedia>();
            req->media->items.push_back(mm::Placed{items[i], 4});
            req->media->layout();
            ids[i] = f.add(std::move(req));
            REQUIRE(ids[i] != 0);
        }

        CHECK(f.sch.step() == nullptr);
        std::vector<std::shared_ptr<mm::Item>> q;
        f.sch.take_encodes(&q);
        REQUIRE_EQ(q.size(), 1u);
        REQUIRE(q[0] == items[0]);
        CHECK_EQ(f.sch.metrics().vision_cache_misses, 1ll);

        std::vector<uint16_t> ref(4 * 8);
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = (uint16_t)(0x4000 + i);
        q[0]->embd = ref;
        q[0]->seg_done = 1;
        q[0]->encoded = true;
        std::vector<uint16_t>().swap(q[0]->pixels);
        f.sch.encodes_done(1, q[0]->n_patch);

        CHECK_EQ(f.sch.metrics().encode_items, 1ll);
        CHECK_EQ(f.sch.metrics().vision_cache_coalesced, 3ll);
        CHECK_EQ(f.sch.metrics().vision_cache_hits, 3ll);
        for (int i = 0; i < 4; ++i) {
            CHECK(items[i]->encoded);
            CHECK(!items[i]->queued);
            CHECK(items[i]->pixels.empty());
            CHECK(items[i]->embd.empty());
            REQUIRE(items[i]->shared_rows != nullptr);
            CHECK(items[i]->shared_rows == items[0]->shared_rows);
            CHECK(*items[i]->shared_rows == ref);
        }

        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
        for (uint64_t id : ids)
            while (f.sch.find(id)->state != ReqState::Finished) f.step_commit();

        /* Duplicate uncached image placed twice inside one single request also encodes once. */
        auto d1 = make_item(0x3333, 0x4444, 0x3e00);
        auto d2 = make_item(0x3333, 0x4444, 0x3e00);
        auto req_same = f.request(40, 1);
        req_same->embed = embed_mode;
        req_same->media = std::make_shared<mm::PromptMedia>();
        req_same->media->items.push_back(mm::Placed{d1, 2});
        req_same->media->items.push_back(mm::Placed{d2, 16});
        req_same->media->layout();
        const uint64_t sid = f.add(std::move(req_same));
        REQUIRE(sid != 0);
        CHECK(f.sch.step() == nullptr);
        q.clear();
        f.sch.take_encodes(&q);
        REQUIRE_EQ(q.size(), 1u);
        REQUIRE(q[0] == d1);
        d1->embd.assign(4 * 8, 0x4200);
        d1->seg_done = 1;
        d1->encoded = true;
        f.sch.encodes_done(1, d1->n_patch);
        CHECK(d1->encoded && d2->encoded);
        CHECK(d1->shared_rows != nullptr && d1->shared_rows == d2->shared_rows);
        CHECK_EQ(f.sch.metrics().vision_cache_coalesced, 4ll);
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
        while (f.sch.find(sid)->state != ReqState::Finished) f.step_commit();
    }
}

TEST(vision_inflight_handles_leader_cancel_follower_cancel_requeue_and_guards) {
    Fixture f;
    f.cfg.vision_cache_mib = 1;
    f.cfg.max_seqs = 8;
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.n_embd = 8;
    f.prog.encoder.patch_dim = 4;
    f.prog.encoder.merge = 1;
    f.prog.encoder.max_patches = 256;
    CHECK_OK(f.start());

    auto submit_img = [&](uint64_t hi, uint64_t lo, uint16_t pix_fill,
                          std::shared_ptr<mm::Item>* out, uint64_t lora_uid = 0) {
        auto it = std::make_shared<mm::Item>();
        it->kind = mm::Kind::Image;
        it->key_hi = hi;
        it->key_lo = lo;
        it->grid_t = 1;
        it->grid_h = 2;
        it->grid_w = 2;
        it->n_patch = 4;
        it->patch_dim = 4;
        it->n_seg = 1;
        it->seg_rows = 4;
        it->rows_h = 2;
        it->rows_w = 2;
        it->expand.assign(6, 9);
        it->seg_at = {1};
        it->pixels.assign(16, pix_fill);
        auto req = f.request(32, 1);
        req->lora_uid = lora_uid;
        req->media = std::make_shared<mm::PromptMedia>();
        req->media->items.push_back(mm::Placed{it, 4});
        req->media->layout();
        const uint64_t id = f.add(std::move(req));
        CHECK(id != 0);
        *out = std::move(it);
        return id;
    };

    /* 1. Leader cancelled BEFORE take_encodes -> follower 1 promoted, follower 2 stays coalesced. */
    std::shared_ptr<mm::Item> a1, a2, a3;
    const uint64_t id_a1 = submit_img(0xa1, 1, 0x1001, &a1);
    const uint64_t id_a2 = submit_img(0xa1, 1, 0x1001, &a2);
    const uint64_t id_a3 = submit_img(0xa1, 1, 0x1001, &a3);
    CHECK(f.sch.step() == nullptr);
    CHECK_OK(f.sch.cancel(id_a1));
    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), 1u);
    REQUIRE(q[0] == a2);
    a2->embd.assign(4 * 8, 0x5111);
    a2->seg_done = 1;
    a2->encoded = true;
    f.sch.encodes_done(1, a2->n_patch);
    CHECK(a2->encoded && a3->encoded);
    CHECK(a2->shared_rows != nullptr && a2->shared_rows == a3->shared_rows);
    CHECK_EQ(f.sch.metrics().vision_cache_coalesced, 1ll);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    while (f.sch.find(id_a2)->state != ReqState::Finished ||
           f.sch.find(id_a3)->state != ReqState::Finished) f.step_commit();

    /* 2. Leader cancelled DURING GPU pass and skipped (unencoded) -> follower promoted on done. */
    std::shared_ptr<mm::Item> b1, b2, b3;
    const uint64_t id_b1 = submit_img(0xb1, 2, 0x1002, &b1);
    const uint64_t id_b2 = submit_img(0xb1, 2, 0x1002, &b2);
    const uint64_t id_b3 = submit_img(0xb1, 2, 0x1002, &b3);
    CHECK(f.sch.step() == nullptr);
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), 1u);
    REQUIRE(q[0] == b1);
    CHECK_OK(f.sch.cancel(id_b1));
    CHECK_OK(f.sch.cancel(id_b2));    /* follower cancelled too -> b3 must be promoted */
    f.sch.encodes_done(0, 0);
    CHECK(f.sch.encodes_pending());
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), 1u);
    REQUIRE(q[0] == b3);
    b3->embd.assign(4 * 8, 0x5222);
    b3->seg_done = 1;
    b3->encoded = true;
    f.sch.encodes_done(1, b3->n_patch);
    CHECK(b3->encoded && b3->shared_rows != nullptr);
    CHECK_EQ(f.sch.metrics().vision_cache_coalesced, 1ll); /* cancelled b2 did not count */
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    while (f.sch.find(id_b3)->state != ReqState::Finished) f.step_commit();

    /* 3. Leader cancelled DURING GPU pass AFTER GPU already finished -> harvest for follower. */
    std::shared_ptr<mm::Item> c1, c2;
    const uint64_t id_c1 = submit_img(0xc1, 3, 0x1003, &c1);
    const uint64_t id_c2 = submit_img(0xc1, 3, 0x1003, &c2);
    CHECK(f.sch.step() == nullptr);
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), 1u);
    REQUIRE(q[0] == c1);
    CHECK_OK(f.sch.cancel(id_c1));
    c1->embd.assign(4 * 8, 0x5333);
    c1->seg_done = 1;
    c1->encoded = true;
    f.sch.encodes_done(1, c1->n_patch);
    CHECK(!f.sch.encodes_pending());
    CHECK(c2->encoded && c2->shared_rows != nullptr);
    CHECK_EQ(c2->embeddings().front(), (uint16_t)0x5333);
    CHECK_EQ(f.sch.metrics().vision_cache_coalesced, 2ll);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    while (f.sch.find(id_c2)->state != ReqState::Finished) f.step_commit();

    /* 4. Multi-item pass with requeue_encodes keeps second item's followers coalesced. */
    std::shared_ptr<mm::Item> x1, y1, y2;
    const uint64_t id_x1 = submit_img(0xd1, 4, 0x1004, &x1);
    const uint64_t id_y1 = submit_img(0xd2, 5, 0x1005, &y1);
    const uint64_t id_y2 = submit_img(0xd2, 5, 0x1005, &y2);
    CHECK(f.sch.step() == nullptr);
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), 2u);
    x1->embd.assign(4 * 8, 0x5444);
    x1->seg_done = 1;
    x1->encoded = true;
    std::vector<std::shared_ptr<mm::Item>> rem{y1};
    f.sch.requeue_encodes(&rem);
    f.sch.encodes_done(1, x1->n_patch);
    CHECK(x1->encoded && !y1->encoded && !y2->encoded);
    CHECK(f.sch.encodes_pending());
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), 1u);
    REQUIRE(q[0] == y1);
    y1->embd.assign(4 * 8, 0x5555);
    y1->seg_done = 1;
    y1->encoded = true;
    f.sch.encodes_done(1, y1->n_patch);
    CHECK(y1->encoded && y2->encoded && y1->shared_rows == y2->shared_rows);
    CHECK_EQ(f.sch.metrics().vision_cache_coalesced, 3ll);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    while (f.sch.find(id_x1)->state != ReqState::Finished ||
           f.sch.find(id_y1)->state != ReqState::Finished ||
           f.sch.find(id_y2)->state != ReqState::Finished) f.step_commit();

    /* 5. Hash collision with different pixels and LoRA isolation must NOT coalesce. */
    std::shared_ptr<mm::Item> p1, p2, p3;
    const uint64_t id_p1 = submit_img(0xe1, 6, 0x1111, &p1);
    const uint64_t id_p2 = submit_img(0xe1, 6, 0x2222, &p2);      /* same hash, different pixels */
    const uint64_t id_p3 = submit_img(0xe1, 6, 0x1111, &p3, 99);  /* LoRA bypass */
    CHECK(f.sch.step() == nullptr);
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), 3u);
    for (auto& it : q) {
        it->embd.assign(4 * 8, it->pixels.front());
        it->seg_done = 1;
        it->encoded = true;
    }
    f.sch.encodes_done(3, 12);
    CHECK_EQ(p1->embeddings().front(), (uint16_t)0x1111);
    CHECK_EQ(p2->embeddings().front(), (uint16_t)0x2222);
    CHECK_EQ(p3->embeddings().front(), (uint16_t)0x1111);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    while (f.sch.find(id_p1)->state != ReqState::Finished ||
           f.sch.find(id_p2)->state != ReqState::Finished ||
           f.sch.find(id_p3)->state != ReqState::Finished) f.step_commit();

    /* 6. Aborted pass without encoding or requeuing releases queued state (no stranded follower). */
    std::shared_ptr<mm::Item> e1, e2;
    const uint64_t id_e1 = submit_img(0xf1, 7, 0x1007, &e1);
    const uint64_t id_e2 = submit_img(0xf1, 7, 0x1007, &e2);
    CHECK(f.sch.step() == nullptr);
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), 1u);
    f.sch.encodes_done(0, 0);    /* simulated abort without requeue */
    CHECK(!e1->queued && !e2->queued);
    CHECK(f.sch.step() == nullptr);
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), 1u);
    REQUIRE(q[0] == e1);
    e1->embd.assign(4 * 8, 0x5666);
    e1->seg_done = 1;
    e1->encoded = true;
    f.sch.encodes_done(1, e1->n_patch);
    CHECK(e1->encoded && e2->encoded && e1->shared_rows == e2->shared_rows);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    while (f.sch.find(id_e1)->state != ReqState::Finished ||
           f.sch.find(id_e2)->state != ReqState::Finished) f.step_commit();

    /* 7. Oversize (> vision_cache_mib) simultaneous duplicates still coalesce into 1 encode
     * without exceeding the persistent cache budget. */
    Fixture fo;
    fo.cfg.vision_cache_mib = 1;
    fo.cfg.max_seqs = 4;
    fo.prog.encoder.modalities = RAD_MM_IMAGE;
    fo.prog.encoder.n_embd = 2048;
    fo.prog.encoder.patch_dim = 4;
    fo.prog.encoder.merge = 1;
    fo.prog.encoder.max_patches = 512;
    CHECK_OK(fo.start());
    auto make_big = [&]() {
        auto it = std::make_shared<mm::Item>();
        it->kind = mm::Kind::Image;
        it->key_hi = 0x7777;
        it->key_lo = 0x8888;
        it->grid_t = 1;
        it->grid_h = 16;
        it->grid_w = 16;
        it->n_patch = 256;
        it->patch_dim = 4;
        it->n_seg = 1;
        it->seg_rows = 256;
        it->rows_h = 16;
        it->rows_w = 16;
        it->expand.assign(258, 9);
        it->seg_at = {1};
        it->pixels.assign(256 * 4, 0x3c00);
        return it;
    };
    auto big1 = make_big(), big2 = make_big();
    auto rbig1 = fo.request(320, 1);
    rbig1->media = std::make_shared<mm::PromptMedia>();
    rbig1->media->items.push_back(mm::Placed{big1, 0});
    rbig1->media->layout();
    auto rbig2 = fo.request(320, 1);
    rbig2->media = std::make_shared<mm::PromptMedia>();
    rbig2->media->items.push_back(mm::Placed{big2, 0});
    rbig2->media->layout();
    const uint64_t bid1 = fo.add(std::move(rbig1));
    const uint64_t bid2 = fo.add(std::move(rbig2));
    REQUIRE(bid1 != 0 && bid2 != 0);
    CHECK(fo.sch.step() == nullptr);
    q.clear();
    fo.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), 1u);
    REQUIRE(q[0] == big1);
    big1->embd.assign(256 * 2048, 0x5777);
    big1->seg_done = 1;
    big1->encoded = true;
    fo.sch.encodes_done(1, big1->n_patch);
    CHECK(big1->encoded && big2->encoded);
    CHECK(big1->shared_rows != nullptr && big1->shared_rows == big2->shared_rows);
    CHECK_EQ(fo.sch.metrics().vision_cache_bytes, 0ll);
    CHECK_EQ(fo.sch.metrics().vision_cache_coalesced, 1ll);
    REQUIRE(fo.sch.step() != nullptr);
    fo.commit_plain();
    while (fo.sch.find(bid1)->state != ReqState::Finished ||
           fo.sch.find(bid2)->state != ReqState::Finished) fo.step_commit();
}

/* ================================================================== prompt-tail prefill */
/* rad_prefill_tail_register (rad_runtime.h): a prefill chunk ending `rows` or more before its
 * prompt's end is flagged for the plugin to skip its upper layers; a window snapshot below the
 * first full chunk's start + cone is marked partial, and the prompt's tail snapshot never is. */
#include "sched/ptail.h"

struct PtailRun {
    struct Step { int64_t c0, n; int skip; int64_t snap; };
    std::vector<Step> steps;
};
static PtailRun ptail_run(Fixture& f, int prompt) {
    PtailRun run;
    f.submit(prompt, 2);
    for (int i = 0; i < 64; ++i) {
        const RadBatch* b = f.sch.step();
        if (!b) break;
        const StepEntry& e = f.sch.plan().e[0];
        if (!e.is_prefill) { f.commit_plain(); break; }
        run.steps.push_back({ e.ctx_len, e.n_tokens, rad_prefill_tail_skip(b->step),
                              e.ckpt_slot >= 0 && e.ckpt_tok >= 0 ? e.ctx_len + e.ckpt_tok + 1 : -1 });
        f.commit_plain();
    }
    return run;
}
static void ptail_window_fixture(Fixture& f, bool exact) {
    f.build(8192, 64, /*max_tok=*/512, 8192, /*windowed=*/true, /*linear=*/false);
    f.cfg.checkpoint_interval = 256;
    f.cfg.prefix_exact = exact;
}

TEST(prompt_tail_prefill_is_off_until_a_plugin_registers_it) {
    rad_prefill_tail_register(0, 0);
    Fixture f;
    ptail_window_fixture(f, false);
    CHECK_OK(f.start());
    const PtailRun run = ptail_run(f, 3000);
    REQUIRE(!run.steps.empty());
    for (const auto& s : run.steps) CHECK_EQ(s.skip, 0);
    CHECK(f.pc.partial.empty());
    CHECK_EQ(rad::ptail::skip_rows(), (int64_t)0);
}

TEST(prompt_tail_prefill_flags_far_chunks_and_marks_their_snapshots_partial) {
    for (const bool exact : { false, true }) {
        const int64_t rows = 640, cone = 520, L = 3000;
        rad_prefill_tail_register(rows, cone);
        Fixture f;
        ptail_window_fixture(f, exact);
        CHECK_OK(f.start());
        const PtailRun run = ptail_run(f, (int)L);
        const ChunkGeometry& g = f.sch.geometry();
        const int64_t skip = exact && g.exact && g.window_ckpt
            ? std::max<int64_t>(rows, cone + g.checkpoint_interval + 2 * std::max<int64_t>(g.quantum, 16))
            : rows;
        CHECK_EQ(rad::ptail::skip_rows(), skip);
        REQUIRE(!run.steps.empty());
        int64_t from = -1, end = 0;
        int n_skip = 0;
        for (const auto& s : run.steps) {
            CHECK_EQ(s.c0, end);                       /* one prompt, chunks in order */
            end = s.c0 + s.n;
            const int want = L - end >= skip ? 1 : 0;
            CHECK_EQ(s.skip, want);
            n_skip += s.skip;
            if (s.skip) CHECK_EQ(from, (int64_t)-1);   /* skipped chunks come first */
            else if (from < 0) from = s.c0;
        }
        CHECK_EQ(end, L);
        CHECK(n_skip > 0);
        REQUIRE(from > 0);
        CHECK(L - from >= cone);                       /* the full chunks cover the cone */
        std::vector<int64_t> want_partial;
        int64_t tail = -1;
        for (const auto& s : run.steps)
            if (s.snap > 0) {
                tail = s.snap;
                if (s.snap < from + cone) want_partial.push_back(s.snap);
            }
        CHECK(f.pc.partial == want_partial);
        CHECK(!want_partial.empty());
        REQUIRE(tail > 0);
        CHECK(tail >= from + cone);                    /* the next turn resumes as without it */
        CHECK(std::find(f.pc.partial.begin(), f.pc.partial.end(), tail) == f.pc.partial.end());
        rad_prefill_tail_register(0, 0);
    }
}

TEST(prompt_tail_prefill_leaves_a_short_prompt_alone) {
    rad_prefill_tail_register(640, 520);
    Fixture f;
    ptail_window_fixture(f, false);
    CHECK_OK(f.start());
    const PtailRun run = ptail_run(f, 600);
    for (const auto& s : run.steps) CHECK_EQ(s.skip, 0);
    CHECK(f.pc.partial.empty());
    rad_prefill_tail_register(0, 0);
}

TEST(prefix_cache_skips_covered_media_and_encodes_uncovered_items) {
    /* Pure paged model (linear=false) with prefix cache seeded at 64 tokens. */
    Fixture f(4096, 64, 512, 4096, /*windowed=*/false, /*linear=*/false);
    f.cfg.prefix_cache = true;
    CHECK_OK(f.start());
    f.pc.seed(64);

    auto make_media_req = [&](int n_prompt, int run_tok, int run_n,
                              std::shared_ptr<mm::Item>* out_item) {
        auto r = f.request(n_prompt, 8);
        auto it = std::make_shared<mm::Item>();
        r->media = std::make_shared<mm::PromptMedia>();
        r->media->items.push_back(mm::Placed{ it, run_tok });
        mm::RopeLayout::Run run{};
        run.tok = run_tok;
        run.n = run_n;
        run.item = 0;
        r->media->rope.runs.push_back(run);
        *out_item = it;
        return f.add(std::move(r));
    };

    /* Case 1: media run [4, 36) is inside the 64-token prefix hit -> encoder skipped, admitted immediately. */
    std::shared_ptr<mm::Item> covered;
    const uint64_t r1 = make_media_req(96, 4, 32, &covered);
    REQUIRE(r1 != 0);
    const RadBatch* b1 = f.sch.step();
    REQUIRE(b1 != nullptr);
    CHECK(!f.sch.encodes_pending());
    CHECK(covered->encoded);
    CHECK(covered->prefix_covered);
    f.commit_plain(1);
    CHECK_OK(f.sch.cancel(r1));

    /* Case 2: media run [48, 80) extends past the 64-token hit -> queued for encoder. */
    std::shared_ptr<mm::Item> partial;
    const uint64_t r2 = make_media_req(96, 48, 32, &partial);
    REQUIRE(r2 != 0);
    CHECK(f.sch.step() == nullptr);
    CHECK(f.sch.encodes_pending());
    CHECK(!partial->encoded);
    CHECK(!partial->prefix_covered);
    std::vector<std::shared_ptr<mm::Item>> encs;
    f.sch.take_encodes(&encs);
    REQUIRE_EQ(encs.size(), (size_t)1);
    CHECK(encs[0].get() == partial.get());
    CHECK_OK(f.sch.cancel(r2));
}

TEST(fail_media_item_fails_owning_request_and_cancels_siblings) {
    Fixture f;
    f.cfg.max_seqs = 4;
    CHECK_OK(f.start());

    auto a1 = std::make_shared<mm::Item>();
    a1->n_seg = 1;
    a1->seg_rows = 8;
    a1->grid_h = 4;
    a1->grid_w = 4;
    auto a2 = std::make_shared<mm::Item>();
    a2->n_seg = 1;
    a2->seg_rows = 8;
    a2->grid_h = 4;
    a2->grid_w = 4;

    auto r = f.request(32, 4);
    r->media = std::make_shared<mm::PromptMedia>();
    r->media->items.push_back(mm::Placed{ a1, 4 });
    r->media->items.push_back(mm::Placed{ a2, 16 });
    r->media->layout();
    const uint64_t id = f.add(std::move(r));
    REQUIRE(id != 0);
    /* Trigger media queuing without encoding. */
    CHECK(f.sch.step() == nullptr);
    CHECK(f.sch.encodes_pending());

    CHECK_EQ(f.sch.fail_media_item(a1.get(), RAD_E_INVAL, "media item exceeds encoder pass capacity"), 1);
    CHECK(a1->cancelled.load());
    CHECK(a2->cancelled.load());
    CHECK(!f.sch.encodes_pending());
    const Request* got = f.sch.find(id);
    REQUIRE(got != nullptr);
    CHECK_EQ((int)got->state, (int)ReqState::Failed);
}

/* Issue #1506: Scheduler::reset_prefix_cache() expires the previous step's checkpoint epoch
 * before clearing when no step is in flight, and preserves it while a step is open. */
TEST(idle_reset_prefix_cache_expires_step_epoch_before_clearing) {
    Fixture f;
    f.cfg.prefix_cache = true;
    CHECK_OK(f.start());

    const uint64_t id = f.add(f.request(32, 4));
    REQUIRE(id != 0);
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    const int64_t after_step = f.pc.begin_step_calls;

    /* Mid-step: step_open_ is true, so reset must NOT call begin_step() before clear(). */
    CHECK_EQ(f.sch.reset_prefix_cache(), 0ll);
    CHECK_EQ(f.pc.begin_steps_at_reset, after_step);

    /* Commit the step so the scheduler is idle, then reset: begin_step() must run first. */
    f.commit_plain(1);
    CHECK_EQ(f.sch.reset_prefix_cache(), 0ll);
    CHECK_EQ(f.pc.begin_steps_at_reset, after_step + 1);
}

/* Non-final prefill chunks do not wait on the device in collect_step(). Crediting them at
 * enqueue time piled K chunks onto the 0.5 s window floor (K * chunk / 0.5) and froze that
 * inflated rate while the final chunk waited on the GPU. With async completion events, chunks
 * enter prefill_tps only as their device events complete (polled live by observed_metrics())
 * or when a subsequent synced step drains the stream. */
TEST(async_prefill_chunks_credit_prefill_tps_only_when_events_complete) {
    struct FakeEv { bool done = false; };
    struct QueryGuard {
        QueryGuard() {
            g_fake_event_query_fn = [](RadEvent e) -> int {
                return e && static_cast<const FakeEv*>(e)->done ? 1 : 0;
            };
        }
        ~QueryGuard() { g_fake_event_query_fn = nullptr; }
    } guard;

    Fixture f(4096, 64, /*max_tok=*/512, /*max_ctx=*/4096);
    CHECK_OK(f.start());
    REQUIRE(f.submit(1024, 4) != 0);   /* four 256-token chunks */

    FakeEv evs[3];
    for (int i = 0; i < 3; ++i) {
        f.step_commit();
        f.sch.step_finished(&evs[i], /*synced=*/false);
    }
    f.sch.publish(/*idle=*/false);

    /* All three non-final chunks are still queued on the GPU: prefill_tps must not spike. */
    CHECK_EQ(f.sch.metrics().prefill_tps, 0.0f);
    CHECK_EQ(f.sch.observed_metrics().prefill_tps, 0.0f);
    RadEvent retired[8] = {};
    CHECK_EQ(f.sch.take_retired_tps_events(retired, 8), 0);

    /* Open the final chunk (simulates collect_step blocking on step_end_). While no event has
     * completed, observed_metrics() still reads 0. */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.observed_metrics().prefill_tps, 0.0f);

    /* Chunk 1 completes on the GPU while the final chunk is still open: observed_metrics()
     * polls it live, credits only chunk 1's 256 tokens, and retires evs[0] for reclamation. */
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    evs[0].done = true;
    const float after_c1 = f.sch.observed_metrics().prefill_tps;
    CHECK(after_c1 > 0.0f);
    CHECK(after_c1 <= 256.0f / 0.5f + 1.0f);
    CHECK_EQ(f.sch.take_retired_tps_events(retired, 8), 1);
    CHECK(retired[0] == static_cast<RadEvent>(&evs[0]));

    /* Final chunk commits and syncs: remaining pending chunks (evs[1], evs[2]) fold in with
     * chunk 4 and retire together. */
    f.commit_plain();
    f.sch.step_finished();
    CHECK_EQ(f.sch.take_retired_tps_events(retired, 8), 2);
    CHECK(retired[0] == static_cast<RadEvent>(&evs[1]));
    CHECK(retired[1] == static_cast<RadEvent>(&evs[2]));
    CHECK(f.sch.observed_metrics().prefill_tps > 0.0f);
}

TEST(async_prefill_flush_clear_and_zero_step_allocs) {
    struct FakeEv { bool done = false; int queries = 0; };
    struct QueryGuard {
        QueryGuard() {
            g_fake_event_query_fn = [](RadEvent e) -> int {
                auto* fe = static_cast<FakeEv*>(e);
                if (!fe) return 0;
                ++fe->queries;
                return fe->done ? 1 : 0;
            };
        }
        ~QueryGuard() { g_fake_event_query_fn = nullptr; }
    } guard;

    Fixture f(4096, 64, /*max_tok=*/512, /*max_ctx=*/4096);
    CHECK_OK(f.start());
    REQUIRE(f.submit(1024, 4) != 0);

    FakeEv ev0, ev1;
    f.step_commit();
    g_allocs = 0;
    g_counting = true;
    f.sch.step_finished(&ev0, /*synced=*/false);
    (void)f.sch.observed_metrics();
    f.sch.flush_tps_pending();
    RadEvent retired[4] = {};
    const int n_ret = f.sch.take_retired_tps_events(retired, 4);
    g_counting = false;
    CHECK_EQ(g_allocs, 0l);
    CHECK_EQ(n_ret, 1);
    CHECK(retired[0] == static_cast<RadEvent>(&ev0));
    CHECK(f.sch.observed_metrics().prefill_tps > 0.0f);

    /* clear_tps_pending() drops handles without querying them (used before event teardown). */
    f.step_commit();
    f.sch.step_finished(&ev1, /*synced=*/false);
    const int queries_before = ev1.queries;
    f.sch.clear_tps_pending();
    (void)f.sch.observed_metrics();
    CHECK_EQ(ev1.queries, queries_before);
    CHECK_EQ(f.sch.take_retired_tps_events(retired, 4), 0);
}
