/* cputail_test.cpp -- the CPU tail's worker pool (core/runtime/cputail.cpp) on the host: mailboxes
 * laid out as the post kernel writes them, answered by the real workers, every tail row against a
 * scalar reference of the arithmetic (gate_up per 128-block, bf16, silu x up, bf16, FWHT128, int8 a
 * 128-block, down, bf16). The pool sums its blocks in another order, so a bf16 rounding or an int8
 * code can differ at a tie: the rows agree to a relative L2 bound, not bit for bit. */
#include "rad_test.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "../core/runtime/cputail_state.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <linux/futex.h>
#include <memory>
#include <set>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace rad;

namespace {

uint64_t g_seed = 0x2545F4914F6CDD1Dull;
uint32_t rnd() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_seed >> 33);
}
int8_t code() { return (int8_t)((int)(rnd() % 255u) - 127); }
float bfr(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

bool have_tail_isa() { return ct_isa() > 0; }

/* One expert's slice on a rank: gate_up [2 * fc, E] and down [E, fc], int8 codes with a bf16
 * scale per row and 128 of K. */
struct Expert {
    int64_t fc = 0, E = 0;
    std::vector<int8_t>   gu, dn;
    std::vector<uint16_t> gus, dns;
};
Expert make_expert(int64_t fc, int64_t E) {
    Expert x;
    x.fc = fc; x.E = E;
    x.gu.resize((size_t)(2 * fc * E));
    x.dn.resize((size_t)(E * fc));
    x.gus.resize((size_t)(2 * fc * (E / 128)));
    x.dns.resize((size_t)(E * (fc / 128)));
    for (auto& c : x.gu) c = code();
    for (auto& c : x.dn) c = code();
    for (auto& s : x.gus) s = rad_f32_to_bf16(0.0005f + 0.001f * (float)(rnd() % 1000u) / 1000.0f);
    for (auto& s : x.dns) s = rad_f32_to_bf16(0.0005f + 0.001f * (float)(rnd() % 1000u) / 1000.0f);
    return x;
}

/* The tail's arithmetic for one row of activation codes `a` (E int8, scales `as` a group of ag). */
void ref_row(const Expert& x, const int8_t* a, const float* as, int ag, float* out) {
    const int64_t E = x.E, fc = x.fc, nb = E / 128, nbk = fc / 128;
    std::vector<float> g((size_t)(2 * fc));
    for (int64_t n = 0; n < 2 * fc; ++n) {
        float acc = 0.f;
        for (int64_t b = 0; b < nb; ++b) {
            int32_t s = 0;
            for (int i = 0; i < 128; ++i)
                s += (int32_t)a[b * 128 + i] * (int32_t)x.gu[(size_t)(n * E + b * 128 + i)];
            acc += (float)s * (as[b * 128 / ag] * rad_bf16_to_f32(x.gus[(size_t)(n * nb + b)]));
        }
        g[(size_t)n] = bfr(acc);
    }
    std::vector<float> v((size_t)fc);
    for (int64_t i = 0; i < fc; ++i) {
        const float gt = g[(size_t)i], up = g[(size_t)(fc + i)];
        v[(size_t)i] = bfr(gt / (1.0f + std::exp(-gt)) * up);
    }
    std::vector<int8_t> q((size_t)fc);
    std::vector<float>  qs((size_t)nbk);
    for (int64_t b = 0; b < nbk; ++b) {
        float* p = v.data() + b * 128;
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float l = p[j], r = p[j + h];
                    p[j] = l + r;
                    p[j + h] = l - r;
                }
        float amax = 0.f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(p[i]));
        const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
        for (int i = 0; i < 128; ++i) {
            const float c = std::min(127.f, std::max(-127.f, p[i] * inv));
            q[(size_t)(b * 128 + i)] = (int8_t)std::nearbyint(c);
        }
        qs[(size_t)b] = sc;
    }
    for (int64_t n = 0; n < E; ++n) {
        float acc = 0.f;
        for (int64_t b = 0; b < nbk; ++b) {
            int32_t s = 0;
            for (int i = 0; i < 128; ++i)
                s += (int32_t)q[(size_t)(b * 128 + i)] * (int32_t)x.dn[(size_t)(n * fc + b * 128 + i)];
            acc += (float)s * (qs[(size_t)b] * rad_bf16_to_f32(x.dns[(size_t)(n * nbk + b)]));
        }
        out[n] = bfr(acc);
    }
}

void futex_wake(std::atomic<uint32_t>* w) {
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

/* A CtState as Ctx::ct_open lays it out, in ordinary host memory, and its workers. */
struct Pool {
    CtState x;
    std::unique_ptr<CtBox> box{ new CtBox() };
    alignas(64) uint32_t done[16] = {};
    std::vector<uint16_t> plane;
    CtStats st{};

    explicit Pool(int nthr) {
        x.rank = 0;
        x.nthr = nthr;
        x.box = box.get();
        x.done = done;
        plane.assign((size_t)kCtMaxSlots * kCtMaxEmbd, 0xFFFF);
        x.plane = plane.data();
        x.hst = &st;
        x.layers.resize(kCtMaxLayers);
        x.a_q.assign((size_t)kCtMaxRows * kCtMaxEmbd, 0);
        x.a_bias.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 8), 0);
        x.a_sc.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 128), 0.f);
        x.gbuf.assign((size_t)kCtMaxSlots * 2 * kCtMaxFf, 0.f);
        x.q_q.assign((size_t)kCtMaxSlots * kCtMaxFf, 0);
        x.q_bias.assign((size_t)kCtMaxSlots * (kCtMaxFf / 8), 0);
        x.q_sc.assign((size_t)kCtMaxSlots * (kCtMaxFf / 128), 0.f);
        x.last_log_ns = rad_mono_ns();
        x.eng_idle.store(0);   /* as after Ctx::ct_kick: thread 0 polls */
    }
    void start() {
        CtState* xs = &x;
        for (int i = 0; i < x.nthr; ++i) x.thr.emplace_back([xs, i] { ct_worker(*xs, i); });
    }
    void stop() {
        ct_stop_workers(x);
    }
    ~Pool() { stop(); }
    bool wait_done(uint32_t seq, int ms) {
        const auto t0 = std::chrono::steady_clock::now();
        while (__atomic_load_n(done, __ATOMIC_ACQUIRE) != seq)
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(ms)) return false;
        return true;
    }
};

/* One pass: `rows` tokens of top_k slots, the experts in `ex` taking the listed slots, laid out the
 * way the post kernel lays them out (each job's rows consecutive from row0, `slot` by row). */
struct Pass {
    int rows = 0, top_k = 0, a_group = 128;
    std::vector<int8_t> aq;     /* [rows][E] */
    std::vector<float>  as;     /* [rows][E / a_group] */
    struct Job { int ex; int cls; std::vector<int> slots; };
    std::vector<Job> jobs;
};

/* Posts the pass into the box under `seq`, waits for the pool, and checks every tail row. */
void run_pass(Pool& p, const Pass& ps, const std::vector<Expert>& ex, int layer, uint32_t seq,
              double* rel_out) {
    const int64_t E = ex[0].E;
    CtBox* b = p.box.get();
    int row = 0;
    b->n_jobs = (int32_t)ps.jobs.size();
    for (size_t j = 0; j < ps.jobs.size(); ++j) {
        const Pass::Job& jb = ps.jobs[j];
        const Expert& e = ex[(size_t)jb.ex];
        CtJob& o = b->jobs[j];
        o.gu = (uint64_t)(uintptr_t)e.gu.data();
        o.gus = (uint64_t)(uintptr_t)e.gus.data();
        o.dn = (uint64_t)(uintptr_t)e.dn.data();
        o.dns = (uint64_t)(uintptr_t)e.dns.data();
        o.cls = jb.cls; o.row0 = row; o.n = (int32_t)jb.slots.size(); o.pad = 0;
        for (int s : jb.slots) b->slot[row++] = s;
    }
    b->rows = ps.rows; b->top_k = ps.top_k; b->layer = layer;
    b->n_embd = (int32_t)E; b->a_group = ps.a_group; b->check = 0;
    std::memcpy(b->aq, ps.aq.data(), ps.aq.size());
    std::memcpy(b->as, ps.as.data(), ps.as.size() * sizeof(float));
    std::fill(p.plane.begin(), p.plane.end(), (uint16_t)0xFFFF);
    __atomic_store_n(&b->seq, seq, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(seq, 5000));

    const int nas = (int)(E / ps.a_group);
    double d2 = 0, r2 = 0;
    std::vector<float> want((size_t)E);
    row = 0;
    for (const Pass::Job& jb : ps.jobs)
        for (int s : jb.slots) {
            const int t = s / ps.top_k;
            ref_row(ex[(size_t)jb.ex], ps.aq.data() + (size_t)t * E, ps.as.data() + (size_t)t * nas,
                    ps.a_group, want.data());
            for (int64_t n = 0; n < E; ++n) {
                const double g = rad_bf16_to_f32(p.plane[(size_t)(row * E + n)]), w = want[(size_t)n];
                d2 += (g - w) * (g - w);
                r2 += w * w;
            }
            ++row;
        }
    /* Rows past the tail's are not written. */
    for (size_t i = (size_t)(row * E); i < (size_t)((row + 1) * E); ++i)
        CHECK_EQ(p.plane[i], (uint16_t)0xFFFF);
    *rel_out = r2 > 0 ? std::sqrt(d2 / r2) : 0.0;
}

Pass make_pass(int rows, int top_k, int64_t E, int a_group, int n_ex) {
    Pass ps;
    ps.rows = rows; ps.top_k = top_k; ps.a_group = a_group;
    ps.aq.resize((size_t)(rows * E));
    for (auto& c : ps.aq) c = code();
    ps.as.resize((size_t)(rows * (E / a_group)));
    for (auto& s : ps.as) s = 0.005f + 0.01f * (float)(rnd() % 1000u) / 1000.0f;
    /* Slot (t, j) to expert (t * 7 + j * 3) % n_ex, every expert that gets a slot one job. */
    std::vector<std::vector<int>> by((size_t)n_ex);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < top_k; ++j) by[(size_t)((t * 7 + j * 3) % n_ex)].push_back(t * top_k + j);
    for (int e = 0; e < n_ex; ++e)
        if (!by[(size_t)e].empty()) ps.jobs.push_back({ e, e & 1, by[(size_t)e] });
    return ps;
}

}  // namespace

TEST(the_pool_answers_every_mailbox_with_the_tails_rows) {
    if (!have_tail_isa()) SKIP("the host has no CPU tail level (AVX2 + FMA)");
    /* Two parity classes of different widths (128 and 256 of an expert on this rank), 256 wide,
     * activation scales a group of 128 and of 256, from one token to the 16-token bound. */
    const int64_t E = 256;
    std::vector<Expert> ex;
    for (int e = 0; e < 6; ++e) ex.push_back(make_expert(e & 1 ? 256 : 128, E));
    Pool p(3);
    const int layer = 5;
    p.x.layers[(size_t)layer].wq[0] = 128;
    p.x.layers[(size_t)layer].wq[1] = 256;
    p.x.layers[(size_t)layer].wmax = 256;
    p.start();
    uint32_t seq = 0;
    struct Case { int rows, top_k, a_group; };
    for (const Case cs : { Case{ 1, 4, 128 }, Case{ 4, 4, 256 }, Case{ 16, 2, 128 },
                           Case{ 3, 6, 128 } }) {
        const Pass ps = make_pass(cs.rows, cs.top_k, E, cs.a_group, (int)ex.size());
        double rel = 1;
        run_pass(p, ps, ex, layer, ++seq, &rel);
        std::printf("  %d token(s) x top-%d, a_group %d: %zu jobs, rel l2 %.3e\n", cs.rows, cs.top_k,
                    cs.a_group, ps.jobs.size(), rel);
        CHECK(rel < 1e-2);
    }
    p.stop();   /* joined: thread 0's counters are settled */
    CHECK_EQ(p.x.n_layers, (uint64_t)seq);
}

TEST(an_idle_pool_sleeps_and_a_kick_wakes_it) {
    if (!have_tail_isa()) SKIP("the host has no CPU tail level (AVX2 + FMA)");
    const int64_t E = 128;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    Pool p(2);
    p.x.idle_ns = 2000000ull;   /* 2 ms */
    const int layer = 0;
    p.x.layers[0].wq[0] = p.x.layers[0].wq[1] = p.x.layers[0].wmax = 128;
    p.start();
    const Pass ps = make_pass(2, 2, E, 128, 2);
    double rel = 1;
    run_pass(p, ps, ex, layer, 1, &rel);
    CHECK(rel < 1e-2);
    /* The step loop's idle branch (Ctx::ct_idle): thread 0 blocks on its futex. */
    p.x.idle_since_ns.store(0);
    p.x.eng_idle.store(1);
    const auto t0 = std::chrono::steady_clock::now();
    while (!p.x.t0_sleeping.load() &&
           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    REQUIRE(p.x.t0_sleeping.load() == 1);
    /* A step is issued (Ctx::ct_kick), then its mailbox. */
    p.x.eng_idle.store(0);
    p.x.kick.fetch_add(1);
    futex_wake(&p.x.kick);
    const auto t1 = std::chrono::steady_clock::now();
    run_pass(p, ps, ex, layer, 2, &rel);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    p.stop();   /* joined: thread 0's counters are settled */
    std::printf("  woke and answered in %.2f ms after %llu sleep(s)\n", ms,
                (unsigned long long)p.x.t0_sleeps);
    CHECK(rel < 1e-2);
    CHECK(p.x.t0_sleeps >= 1);
    CHECK(ms < 500.0);
}

TEST(ctbox_in_flight_gate_blocks_repost_until_late_worker_finishes) {
    /* Verify the CtCtl::in_flight protocol with a live worker pool (0-job mailboxes need no VNNI,
     * so this regression test runs on every host): after a merge timeout leaves `in_flight = 1`,
     * subsequent posts must be blocked without touching CtBox until the late worker publishes
     * `*done == ctl.ctr`, after which offloading resumes cleanly. */
    CHECK_EQ(ct_ctl_next_seq(0u), 1u);
    CHECK_EQ(ct_ctl_next_seq(0xFFFFFFFFu), 1u);

    Pool p(3);
    p.x.idle_ns = 1000000ull;   /* 1 ms */
    p.x.idle_since_ns.store(0);
    p.x.eng_idle.store(1);
    p.start();

    /* Case A: thread 0 is asleep on `kick` when mailbox 1 is posted and times out. */
    const auto sleep_t0 = std::chrono::steady_clock::now();
    while (!p.x.t0_sleeping.load() &&
           std::chrono::steady_clock::now() - sleep_t0 < std::chrono::seconds(3))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    REQUIRE(p.x.t0_sleeping.load() == 1);
    /* Give thread 0 a short margin past `t0_sleeping = 1` to enter `futex_wait`. */
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    CtCtl ctl{};
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CtBox* b = p.box.get();
    b->n_jobs = 0; b->rows = 0; b->top_k = 1; b->layer = 7;
    b->n_embd = 128; b->a_group = 128; b->check = 0;
    const uint32_t s1 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s1;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s1, __ATOMIC_RELEASE);

    /* Simulate a merge timeout before thread 0 wakes: `ctl.in_flight` stays 1. */
    CHECK(!p.wait_done(s1, 10));
    for (int attempt = 0; attempt < 10; ++attempt) {
        CHECK(!ct_ctl_try_claim_box(&ctl, p.done));
        CHECK_EQ(ctl.in_flight, 1u);
        CHECK_EQ(ctl.ctr, s1);
        CHECK_EQ(b->layer, 7);
    }

    /* Wake thread 0: it reads the intact mailbox 1 and publishes `*done = s1`. */
    p.x.eng_idle.store(0);
    p.x.kick.fetch_add(1);
    futex_wake(&p.x.kick);
    REQUIRE(p.wait_done(s1, 5000));

    /* Next post observes `*done == ctl.ctr`, clears `in_flight`, and posts mailbox 2. */
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CHECK_EQ(ctl.in_flight, 0u);
    b->layer = 8;
    const uint32_t s2 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s2;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s2, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(s2, 5000));
    ctl.in_flight = 0u;   /* normal non-timeout merge clears in_flight */

    /* Case B: thread 0 is actively stalled mid-layer (stall_ms = 200) when merge times out. */
    p.x.stall_layer = 9;
    p.x.stall_after = 0;
    p.x.stall_ms = 200;
    p.x.stalled = false;
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    b->layer = 9;
    const uint32_t s3 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s3;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s3, __ATOMIC_RELEASE);

    CHECK(!p.wait_done(s3, 15));
    CHECK(!ct_ctl_try_claim_box(&ctl, p.done));
    CHECK_EQ(ctl.in_flight, 1u);
    CHECK_EQ(b->layer, 9);

    REQUIRE(p.wait_done(s3, 5000));
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CHECK_EQ(ctl.in_flight, 0u);
    b->layer = 10;
    const uint32_t s4 = ct_ctl_next_seq(ctl.ctr);
    ctl.ctr = s4;
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, s4, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(s4, 5000));
    ctl.in_flight = 0u;

    /* Sticky `dead` permanently blocks claims even when `in_flight == 0`. */
    ctl.dead = 1u;
    CHECK(!ct_ctl_try_claim_box(&ctl, p.done));

    p.stop();
    CHECK_EQ(p.x.n_layers, 4ull);
}

TEST(timeout_repost_preserves_box_pointers_and_accuracy) {
    if (!have_tail_isa()) SKIP("the host has no CPU tail level (AVX2 + FMA)");
    const int64_t E = 128;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    Pool p(3);
    p.x.layers[0].wq[0] = p.x.layers[0].wq[1] = p.x.layers[0].wmax = 128;
    p.x.stall_layer = 0;
    p.x.stall_after = 0;
    p.x.stall_ms = 200;
    p.start();

    CtCtl ctl{};
    const Pass ps1 = make_pass(2, 2, E, 128, 2);
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    CtBox* b = p.box.get();
    int row = 0;
    b->n_jobs = (int32_t)ps1.jobs.size();
    for (size_t j = 0; j < ps1.jobs.size(); ++j) {
        const Pass::Job& jb = ps1.jobs[j];
        const Expert& e = ex[(size_t)jb.ex];
        CtJob& o = b->jobs[j];
        o.gu = (uint64_t)(uintptr_t)e.gu.data();
        o.gus = (uint64_t)(uintptr_t)e.gus.data();
        o.dn = (uint64_t)(uintptr_t)e.dn.data();
        o.dns = (uint64_t)(uintptr_t)e.dns.data();
        o.cls = jb.cls; o.row0 = row; o.n = (int32_t)jb.slots.size(); o.pad = 0;
        for (int s : jb.slots) b->slot[row++] = s;
    }
    b->rows = ps1.rows; b->top_k = ps1.top_k; b->layer = 0;
    b->n_embd = (int32_t)E; b->a_group = ps1.a_group; b->check = 0;
    std::memcpy(b->aq, ps1.aq.data(), ps1.aq.size());
    std::memcpy(b->as, ps1.as.data(), ps1.as.size() * sizeof(float));
    ctl.ctr = ct_ctl_next_seq(ctl.ctr);
    ctl.in_flight = 1u;
    __atomic_store_n(&b->seq, ctl.ctr, __ATOMIC_RELEASE);

    /* Timeout while worker is mid-stall: reposts are blocked, keeping weight pointers intact. */
    CHECK(!p.wait_done(ctl.ctr, 15));
    CHECK(!ct_ctl_try_claim_box(&ctl, p.done));
    REQUIRE(p.wait_done(ctl.ctr, 5000));

    /* Next layer claims cleanly and matches scalar reference. */
    REQUIRE(ct_ctl_try_claim_box(&ctl, p.done));
    const Pass ps2 = make_pass(2, 2, E, 128, 2);
    double rel = 1.0;
    run_pass(p, ps2, ex, 0, ct_ctl_next_seq(ctl.ctr), &rel);
    CHECK(rel < 1e-2);
    p.stop();
}

TEST(dead_state_is_isolated_per_engine_group) {
    int eng_a = 0, eng_b = 0;
    CtStats st_a0{}, st_a1{}, st_b0{};
    CtState a0, a1, b0;
    a0.rank = 0; a0.hst = &st_a0; a0.group_key = &eng_a; a0.group_dead = ct_group_dead_acquire(&eng_a);
    a1.rank = 1; a1.hst = &st_a1; a1.group_key = &eng_a; a1.group_dead = ct_group_dead_acquire(&eng_a);
    b0.rank = 0; b0.hst = &st_b0; b0.group_key = &eng_b; b0.group_dead = ct_group_dead_acquire(&eng_b);

    CHECK(a0.group_dead.get() == a1.group_dead.get());
    CHECK(a0.group_dead.get() != b0.group_dead.get());

    /* Rank 0 of engine A dies: rank 1 of engine A follows, while engine B stays alive. */
    st_a0.timeouts = 3;
    st_a0.dead = 1;
    CHECK(!ct_poll_dead(a0));
    CHECK(a0.dead_told);
    CHECK_EQ(a0.group_dead->load(), 1);

    CHECK(ct_poll_dead(a1));
    CHECK(a1.dead_told);
    CHECK(!ct_poll_dead(a1));   /* fires only once */

    CHECK(!ct_poll_dead(b0));
    CHECK(!b0.dead_told);
    CHECK_EQ(b0.group_dead->load(), 0);

    /* After engine A closes all ranks, reusing the same key address starts clean (not poisoned). */
    ct_group_dead_release(a0.group_key, a0.group_dead);
    ct_group_dead_release(a1.group_key, a1.group_dead);
    auto fresh_a = ct_group_dead_acquire(&eng_a);
    CHECK_EQ(fresh_a->load(), 0);
    ct_group_dead_release(&eng_a, fresh_a);
    ct_group_dead_release(b0.group_key, b0.group_dead);

    /* Null key creates strictly private dead flags. */
    auto p0 = ct_group_dead_acquire(nullptr);
    auto p1 = ct_group_dead_acquire(nullptr);
    CHECK(p0.get() != p1.get());
    p0->store(1);
    CHECK_EQ(p1->load(), 0);
}

TEST(worker_cpu_override_base_is_checked_and_default_is_left_to_the_placement) {
    /* Without RADIANCE_CPU_TAIL_CPU0 this function does not choose (ct_place_cpus does). */
    CHECK_EQ(ct_worker_cpu(0, 7, 0, -1, 32), -1);
    CHECK_EQ(ct_worker_cpu(1, 12, 3, -1, 16), -1);

    /* Explicit base: rank r takes base + r * nthr on; past the online CPU count is unpinned. */
    CHECK_EQ(ct_worker_cpu(0, 12, 0, 4, 64), 4);
    CHECK_EQ(ct_worker_cpu(1, 12, 0, 4, 64), 16);
    CHECK_EQ(ct_worker_cpu(1, 12, 3, 4, 20), 19);
    CHECK_EQ(ct_worker_cpu(1, 12, 4, 4, 20), -1);
    CHECK_EQ(ct_worker_cpu(-1, 7, 0, 4, 32), -1);
    CHECK_EQ(ct_worker_cpu(0, 0, 0, 4, 32), -1);
    CHECK_EQ(ct_worker_cpu(0, 7, 7, 4, 32), -1);
    CHECK_EQ(ct_worker_cpu(1, 8, 0, INT_MAX, 32), -1);
}

namespace {
/* A host of `nodes` nodes of `cores` cores each, `smt` threads a core numbered like a dual-socket Xeon's
 * (thread j of core c is c + j * nodes * cores); node n holds cores n*cores .. n*cores+cores-1 and
 * their siblings. */
CtTopo make_topo(int nodes, int cores, int smt) {
    CtTopo t;
    const int per = nodes * cores;
    for (int n = 0; n < nodes; ++n)
        for (int j = 0; j < smt; ++j)
            for (int c = 0; c < cores; ++c) {
                const int cpu = n * cores + c + j * per;
                t.allowed.push_back(cpu);
                t.node_cpus.push_back(cpu);
                t.core[cpu] = n * cores + c;
            }
    std::sort(t.allowed.begin(), t.allowed.end());
    t.node_cpus.clear();
    return t;
}
void set_node(CtTopo& t, int node, int nodes, int cores, int smt) {
    t.node = node;
    t.node_cpus.clear();
    for (int j = 0; j < smt; ++j)
        for (int c = 0; c < cores; ++c) t.node_cpus.push_back(node * cores + c + j * nodes * cores);
}
void restrict_to(CtTopo& t, const std::vector<int>& keep) {
    std::vector<int> a;
    for (int c : t.allowed)
        if (std::find(keep.begin(), keep.end(), c) != keep.end()) a.push_back(c);
    t.allowed = a;
}
bool in_set(const std::vector<int>& v, const std::vector<int>& allowed) {
    for (int c : v)
        if (c >= 0 && std::find(allowed.begin(), allowed.end(), c) == allowed.end()) return false;
    return true;
}
}  // namespace

TEST(default_placement_follows_the_cards_node_and_stays_in_the_allowed_set) {
    std::string how;
    /* One node, 16 cores x 2 threads (a 9950X: two CCDs, not told apart): the first core stays
     * free, one thread a core. Rank 0 gets CPUs 1..7 as the old CCD scheme did; rank 1 gets 8..14
     * (the old scheme's 9..15), because without cache topology the cores are one run. */
    CtTopo r = make_topo(1, 16, 2);
    set_node(r, 0, 1, 16, 2);
    std::vector<int> v = ct_place_cpus(r, 0, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 1 + i);
    CHECK(how.find("node 0") != std::string::npos);
    v = ct_place_cpus(r, 1, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 8 + i);

    /* A dual-socket Xeon: 2 x 20 cores, SMT 2 (siblings n and n + 40). The card on node 0. */
    CtTopo s = make_topo(2, 20, 2);
    set_node(s, 0, 2, 20, 2);
    v = ct_place_cpus(s, 0, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 1 + i);
    /* ... and on node 1: CPUs 21..27, no SMT sibling (60+). */
    set_node(s, 1, 2, 20, 2);
    v = ct_place_cpus(s, 0, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 21 + i);
    CHECK(how.find("node 1") != std::string::npos);

    /* Two ranks on node 1: disjoint slices. */
    std::vector<int> v2 = ct_place_cpus(s, 1, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v2[(size_t)i], 28 + i);
    /* A third and fourth still fit on one thread a core (19 cores after the first). */
    std::set<int> seen;
    for (int slot = 0; slot < 2; ++slot)
        for (int c : ct_place_cpus(s, slot, 7, &how)) CHECK(seen.insert(c).second);

    /* A cpuset of node 1 while the card is on node 0: stays inside it, says remote. */
    CtTopo q = make_topo(2, 20, 2);
    set_node(q, 0, 2, 20, 2);
    std::vector<int> keep;
    for (int c = 20; c < 40; ++c) { keep.push_back(c); keep.push_back(c + 40); }
    restrict_to(q, keep);
    v = ct_place_cpus(q, 0, 7, &how);
    CHECK(in_set(v, q.allowed));
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 21 + i);
    CHECK(how.find("remote") != std::string::npos);

    /* A cpuset of half of node 0 plus a bit of node 1: node-0 CPUs only. */
    CtTopo h = make_topo(2, 20, 2);
    set_node(h, 0, 2, 20, 2);
    restrict_to(h, { 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 24, 25, 26 });
    v = ct_place_cpus(h, 0, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 5 + i);
    CHECK(how.find("remote") == std::string::npos);

    /* SMT off: one thread a core by nature. */
    CtTopo n = make_topo(2, 20, 1);
    set_node(n, 1, 2, 20, 1);
    v = ct_place_cpus(n, 0, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 21 + i);

    /* Node unknown: all allowed CPUs, and it says so. */
    CtTopo u = make_topo(2, 20, 2);
    v = ct_place_cpus(u, 0, 7, &how);
    for (int i = 0; i < 7; ++i) CHECK_EQ(v[(size_t)i], 1 + i);
    CHECK(how.find("unknown") != std::string::npos);

    /* Too few CPUs: the rest stays -1, nothing outside the allowed set, no duplicates. */
    CtTopo f = make_topo(1, 4, 2);
    set_node(f, 0, 1, 4, 2);
    v = ct_place_cpus(f, 0, 7, &how);
    CHECK(in_set(v, f.allowed));
    seen.clear();
    for (int c : v)
        if (c >= 0) CHECK(seen.insert(c).second);
    CHECK_EQ((int)seen.size(), 7);   /* 4 cores x 2 threads: 7 of the 8 CPUs */
    v = ct_place_cpus(f, 1, 7, &how);
    CHECK_EQ(v[0], 7);               /* the last CPU; nothing of its own for the rest */
    CHECK_EQ(v[1], -1);
    CHECK_EQ((int)ct_place_cpus(f, 0, 0, &how).size(), 0);
}

TEST(cpulist_parses_ranges_and_hybrid_pinning_maps_ranks_in_order) {
    const std::vector<int> e = ct_parse_cpulist("8-23\n");
    CHECK_EQ((int)e.size(), 16);
    CHECK_EQ(e.front(), 8);
    CHECK_EQ(e.back(), 23);
    const std::vector<int> m = ct_parse_cpulist("0-1,4,6-7");
    CHECK_EQ((int)m.size(), 5);
    CHECK_EQ(m[2], 4);
    CHECK_EQ(m[4], 7);
    CHECK(ct_parse_cpulist("").empty());
    CHECK(ct_parse_cpulist("x").empty());
    for (int id = 0; id < 7; ++id) {
        CHECK_EQ(ct_worker_cpu_list(e, 0, 7, id), 8 + id);
        CHECK_EQ(ct_worker_cpu_list(e, 1, 7, id), 15 + id);
    }
    CHECK_EQ(ct_worker_cpu_list(e, 2, 7, 2), -1);   /* past the list: unpinned */
    CHECK_EQ(ct_worker_cpu_list(e, 0, 7, 7), -1);   /* id out of range */
}

TEST(watchdog_ticks_scales_with_device_wall_clock_rate) {
    unsigned long long khz = 0;
    /* 100 MHz (RDNA 3/4): 2000 ms = 200,000,000 ticks. */
    CHECK_EQ(ct_watchdog_ticks(2000, 100000, &khz), 200000000ull);
    CHECK_EQ(khz, 100000ull);
    /* 25 MHz (CDNA / Vega): 2000 ms = 50,000,000 ticks (not 4x too slow). */
    CHECK_EQ(ct_watchdog_ticks(2000, 25000, &khz), 50000000ull);
    CHECK_EQ(khz, 25000ull);
    /* Invalid wall_khz falls back safely to 100000 kHz. */
    CHECK_EQ(ct_watchdog_ticks(1500, 0, &khz), 150000000ull);
    CHECK_EQ(khz, 100000ull);
    CHECK_EQ(ct_watchdog_ticks(1500, -5, &khz), 150000000ull);
    CHECK_EQ(khz, 100000ull);
    /* watchdog_ms clamps to [1, 5000]. */
    CHECK_EQ(ct_watchdog_ticks(0, 25000, &khz), 25000ull);
    CHECK_EQ(ct_watchdog_ticks(99999, 25000, &khz), 125000000ull);
}

TEST(shutdown_wakes_sleeping_helpers_without_one_second_stall) {
    /* Wait until thread 0 and all helper threads are blocked in futex_wait, then verify
     * ct_stop_workers() wakes every thread promptly instead of stalling for the 1 s timeout. */
    for (int iter = 0; iter < 5; ++iter) {
        Pool p(4);
        p.x.idle_ns = 1000000ull;   /* 1 ms */
        p.x.idle_since_ns.store(0);
        p.x.eng_idle.store(1);
        p.start();
        const auto wait_t0 = std::chrono::steady_clock::now();
        while ((p.x.t0_sleeping.load() == 0 || p.x.sleepers.load() < 3) &&
               std::chrono::steady_clock::now() - wait_t0 < std::chrono::seconds(3))
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        REQUIRE(p.x.t0_sleeping.load() == 1);
        REQUIRE(p.x.sleepers.load() == 3);

        const auto stop_t0 = std::chrono::steady_clock::now();
        p.stop();
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - stop_t0).count();
        CHECK(ms < 200.0);
    }

    /* Rapid shutdowns right across the idle threshold to stress the futex-entry race window. */
    for (int iter = 0; iter < 10; ++iter) {
        Pool p(4);
        p.x.idle_ns = 1000000ull;   /* 1 ms */
        p.x.idle_since_ns.store(0);
        p.x.eng_idle.store(1);
        p.start();
        if (iter & 3) std::this_thread::sleep_for(std::chrono::milliseconds(iter & 3));
        const auto stop_t0 = std::chrono::steady_clock::now();
        p.stop();
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - stop_t0).count();
        CHECK(ms < 200.0);
    }
}

TEST(shutdown_during_stalled_layer_does_not_deadlock) {
    /* Stop while thread 0 is stalled between reading `box->seq` and publishing `x.go`: helpers
     * must stay alive through the layer's barriers (via `go_stop`, not `stop`) and then exit
     * cleanly once thread 0 completes the layer, never deadlocking at `barrier()`. */
    Pool p(4);
    p.x.stall_layer = 3;
    p.x.stall_after = 0;
    p.x.stall_ms = 120;
    p.start();

    CtBox* b = p.box.get();
    b->n_jobs = 0; b->rows = 0; b->top_k = 1; b->layer = 3;
    b->n_embd = 128; b->a_group = 128; b->check = 0;
    __atomic_store_n(&b->seq, 1u, __ATOMIC_RELEASE);

    /* Wait until thread 0 enters the stall before calling stop(). */
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const auto stop_t0 = std::chrono::steady_clock::now();
    p.stop();
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - stop_t0).count();
    CHECK_EQ(__atomic_load_n(p.done, __ATOMIC_ACQUIRE), 1u);
    CHECK_EQ(p.x.n_layers, 1ull);
    CHECK(ms < 2000.0);
}

/* Regression test: weights equal to int8_t(-128) (valid under libquant clamp=full) paired with
 * negative activations must not overflow 8-bit signed negation and flip the product sign. */
TEST(the_pool_handles_int8_min_weights_without_sign_flip) {
    if (!have_tail_isa()) SKIP("the host has no CPU tail level (AVX2 + FMA)");
    const int64_t E = 256;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    /* Populate gate_up and down weights heavily with -128 (0x80) and activations with negative codes. */
    for (Expert& e : ex) {
        for (size_t i = 0; i < e.gu.size(); ++i) e.gu[i] = (i % 3 == 0) ? (int8_t)-128 : code();
        for (size_t i = 0; i < e.dn.size(); ++i) e.dn[i] = (i % 3 == 0) ? (int8_t)-128 : code();
    }
    Pool p(2);
    const int layer = 2;
    p.x.layers[(size_t)layer].wq[0] = p.x.layers[(size_t)layer].wq[1] = p.x.layers[(size_t)layer].wmax = 128;
    p.start();
    Pass ps = make_pass(4, 2, E, 128, 2);
    for (size_t i = 0; i < ps.aq.size(); ++i)
        ps.aq[i] = (i % 2 == 0) ? (int8_t)-128 : (int8_t)-64;
    double rel = 1;
    run_pass(p, ps, ex, layer, 1, &rel);
    p.stop();
    std::printf("  int8(-128) weights + negative activations: rel l2 %.3e\n", rel);
    CHECK(rel < 1e-2);
}

/* The integer dot of each kernel level is exact over the full int8 range: scales of 1 make the
 * float result the integer sum, which stays below 2^24 here. */
static void check_exact_dot(int isa, const char* name) {
    for (int mode = 0; mode < 5; ++mode)
        for (int nr = 1; nr <= 5; ++nr)
            for (int nb : {1, 2, 3, 8}) {
                const size_t n = (size_t)nb * 128;
                std::vector<int8_t> w(n);
                std::vector<std::vector<int8_t>> a((size_t)nr, std::vector<int8_t>(n));
                for (size_t i = 0; i < n; ++i) {
                    w[i] = mode == 0 ? (int8_t)-128 : mode == 1 ? (int8_t)((i & 1) ? -128 : 127)
                         : mode == 2 ? (int8_t)127 : (int8_t)((int)(rnd() % 256u) - 128);
                    for (int r = 0; r < nr; ++r)
                        a[(size_t)r][i] = mode == 0 ? (int8_t)-128 : mode == 1 ? (int8_t)((i & 2) ? -128 : 127)
                                        : mode == 2 ? (int8_t)-128 : (int8_t)((int)(rnd() % 256u) - 128);
                }
                std::vector<uint16_t> ws((size_t)nb, rad_f32_to_bf16(1.0f));
                std::vector<float> one((size_t)nb, 1.0f);
                std::vector<const int8_t*> ap;
                std::vector<const float*> sp;
                for (int r = 0; r < nr; ++r) { ap.push_back(a[(size_t)r].data()); sp.push_back(one.data()); }
                float out[8] = {};
                ct_dot_test(isa, w.data(), ws.data(), nb, ap.data(), sp.data(), nr, out);
                for (int r = 0; r < nr; ++r) {
                    long long ref = 0;
                    for (size_t i = 0; i < n; ++i) ref += (long long)w[i] * a[(size_t)r][i];
                    if ((long long)out[r] != ref || (float)ref != out[r]) {
                        std::printf("  %s mode %d nr %d nb %d row %d: got %.1f want %lld\n", name, mode, nr, nb, r, out[r], ref);
                        CHECK(false);
                    }
                }
            }
}

TEST(the_plain_avx2_dot_is_exact_over_the_full_int8_range) {
    if (!(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")))
        SKIP("the host has no AVX2 + FMA");
    check_exact_dot(3, "avx2");
    if (ct_isa() > 0 && ct_isa() != 3) check_exact_dot(ct_isa(), "active level");
}

/* A level number the int8 kernels do not have (another expert format's, as RADIANCE_CPU_TAIL_ISA can
 * name it) must not run instructions the host lacks: the form runs the host's best level, and the
 * dot is still exact. */
TEST(a_level_the_int8_form_lacks_runs_the_hosts_best_level) {
    if (!(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")))
        SKIP("the host has no AVX2 + FMA");
    check_exact_dot(4, "level 4");
    check_exact_dot(0, "level 0");
}

/* The limits ct_post holds a layer to, and the line that names the one it breaks. A 35B-A3B layer
 * (2048 x 512, 256 experts, top-8) is within the fallback at one rank and at two; Flash-Next
 * (2560 x 640, top-10) at two ranks (classes 384 and 256), not at one. */
TEST(a_layer_the_tail_cannot_serve_names_the_limit_and_the_values) {
    const rad_weight parts[4] = { 1, 2, 3, 4 };
    auto layer = [&](int64_t n_embd, int64_t wq0, int64_t wq1, int64_t wmax) {
        RadCpuTail d{};
        d.layer = 3; d.rows = 1; d.top_k = 8; d.n_reg = 256; d.a_group = 128;
        d.n_embd = n_embd; d.wq[0] = wq0; d.wq[1] = wq1; d.wmax = wmax;
        d.parts = parts;
        return d;
    };
    std::string why = "unchanged";
    CHECK(ct_post_refusal(layer(2048, 256, 256, 256), &why) == 0);
    CHECK(why == "unchanged");
    CHECK(ct_post_refusal(layer(2560, 384, 256, 384), nullptr) == 0);
    CHECK(ct_post_refusal(layer(2048, 512, 512, kCtFbFf), &why) == 0);
    CHECK(why == "unchanged");

    RadCpuTail fn1 = layer(2560, 640, 640, 640);
    fn1.top_k = 10;
    CHECK(ct_post_refusal(fn1, nullptr) == 13);
    CHECK(ct_post_refusal(fn1, &why) == 13);
    CHECK(why.find("wmax 640 > kCtFbFf 512") != std::string::npos);

    CHECK(ct_post_refusal(layer(4096, 256, 256, 256), &why) == 12);
    CHECK(why.find("n_embd 4096 > kCtFbEmbd 2560") != std::string::npos);
    RadCpuTail d = layer(2048, 256, 256, 256);
    d.a_group = 64;
    CHECK(ct_post_refusal(d, &why) == 7);
    CHECK(why.find("a_group 64") != std::string::npos);
    d = layer(2048, 256, 256, 256);
    d.rows = 16; d.top_k = 32;
    CHECK(ct_post_refusal(d, &why) == 3);
    CHECK(why.find("16 x top_k 32 = 512 > kCtMaxSlots 256") != std::string::npos);
    d = layer(2048, 256, 256, 256);
    d.parts = nullptr;
    CHECK(ct_post_refusal(d, nullptr) == 11);
    /* The first limit broken is the one named, in ct_post's order. */
    CHECK(ct_post_refusal(layer(4096, 640, 640, 640), &why) == 12);
}

/* A layer whose map serves no expert is bound for good but never posted, so it keeps the routed
 * GEMM it has with the tail off (2.10.1's fused gate_up op, whose table holds every expert's
 * gate_up weights a second time). A table not made yet leaves it unbound, to bind later. */
TEST(a_layer_bound_with_no_servable_expert_is_not_posted) {
    CtLayer L;
    CHECK(!ct_layer_posts(L));
    ct_layer_bind(L, false, 256);
    CHECK(!L.bound);
    CHECK(!ct_layer_posts(L));
    ct_layer_bind(L, true, 0);
    CHECK(L.bound);
    CHECK(!ct_layer_posts(L));

    CtLayer M;
    ct_layer_bind(M, true, 1);
    CHECK(M.bound);
    CHECK(ct_layer_posts(M));
}

/* A weight in two tables (the plain gate_up GEMM's, declared first, and the fused op's, declared
 * after it: the chain holds the newest first). A layer whose pass the tail does not post issues
 * the fused op, so only that table is ever made until the tail binds. The map must take the made
 * table; the plain one would leave the layer waiting for ever (stage 1, 2026-12-19). */
TEST(a_weight_in_two_tables_binds_to_the_table_that_is_made) {
    const bool fused_only[2] = { true, false };    /* [0] fused (newest), [1] plain (oldest) */
    const bool plain_only[2] = { false, true };
    const bool both[2]       = { true, true };
    const bool none[2]       = { false, false };
    CHECK(ct_pick_made(fused_only, 2) == 0);
    CHECK(ct_pick_made(plain_only, 2) == 1);
    CHECK(ct_pick_made(both, 2) == 1);     /* both made: the first made, as before */
    CHECK(ct_pick_made(none, 2) == -1);
    CHECK(ct_pick_made(none, 0) == -1);
    const bool one[1] = { true };
    CHECK(ct_pick_made(one, 1) == 0);
}

RAD_TEST_MAIN()
