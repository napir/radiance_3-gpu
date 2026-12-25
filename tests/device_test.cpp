/* device_test.cpp -- the device layer against its own contract.
 *
 * The ordering tests matter most. A backend whose "async" calls execute inline lets every ordering
 * bug above it (a missing rad_event_wait, a staging buffer reused before the mover's copy landed)
 * pass on the host backend and corrupt weights on a card. The event tests make out-of-order
 * execution produce wrong bytes, not just odd timestamps, and run each race several times.
 */
#include "rad_test.h"
#include "host_kargs_main.h"

#include "rad_internal.h"
#include "rad_plugin.h"
#include "device/aql.h"
#include "device/device.h"
#include "device/directio.h"
#include "sched/advance.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <tuple>
#include <functional>
#include <random>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

using rad::DirectFile;
using rad::RAD_DIO_READ;
using rad::RAD_DIO_WRITE;
using rad::RAD_DIO_CREATE;
using rad::RAD_DIO_TRUNC;
using rad::RAD_DIO_ALLOW_BUFFERED;

namespace {

struct Stream {
    RadStream s = nullptr;
    explicit Stream(int hi = 0) { rad_stream_create(&s, hi); }
    ~Stream() { if (s) rad_stream_destroy(s); }
};

struct Event {
    RadEvent e = nullptr;
    Event() { rad_event_create(&e); }
    ~Event() { if (e) rad_event_destroy(e); }
};

/* A rad_dev_alloc allocation of `kind`, freed when it leaves scope (an early return included).
 * It converts to its pointer, so it reads like one. */
template <class T> struct DevBuf {
    T* p;
    int kind;
    DevBuf(int64_t bytes, int k) : p((T*)rad_dev_alloc(bytes, k)), kind(k) {}
    ~DevBuf() { if (p) rad_dev_free(p, kind); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    operator T*() const { return p; }
    T* operator->() const { return p; }
};

/* Deterministic filler, so a torn copy shows up as a mismatch at a known index. */
void fill(uint8_t* p, int64_t n, uint32_t seed) {
    uint32_t x = seed | 1u;
    for (int64_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        p[i] = (uint8_t)(x >> 24);
    }
}

/* False, with the case marked skipped, unless the backend has virtual memory management, and (with
 * `host_visible`) the elastic memory is host memory a test can read back. */
bool need_vmem(bool host_visible = false) {
    if (rad::VMem::supported() && (!host_visible || rad::device_is_host())) return true;
    radtest::skip("%s", host_visible ? "needs host-visible elastic memory"
                                     : "no virtual memory management on this backend");
    return false;
}

bool need_vmem_host() {
    if (!need_vmem()) return false;
    const auto* be = rad::active_backend();
    if (be && be->vmem_commit_host && be->vmem_swap) return true;
    radtest::skip("no host-backed virtual memory on this runtime");
    return false;
}

/* False, with the case marked skipped, on a card. */
bool need_host_backend() {
    if (rad::device_is_host()) return true;
    radtest::skip("host backend only");
    return false;
}

std::string temp_path(const char* tag) {
    /* The working directory (ctest's build directory), not /tmp: /tmp is usually tmpfs, which
     * refuses O_DIRECT, so only the buffered fallback would be exercised. */
    return rad::fmt("./rad_%s_test_%d.bin", tag, (int)getpid());
}

}  /* namespace */

/* ------------------------------------------------------------------ identity */

TEST(backend_reports_itself) {
    const char* name = rad::device_backend_name();
    CHECK(name && *name);
    CHECK_EQ(rad::device_is_host(), std::strcmp(name, "host") == 0);

    const int n = rad_dev_count();
    CHECK(n >= 1);

    RadDeviceProps p{};
    CHECK_OK(rad_dev_props(0, &p));
    CHECK(p.name[0] != '\0');
    CHECK(p.arch[0] != '\0');
    CHECK(p.vram_bytes > 0);
    CHECK(p.vram_free >= 0);
    CHECK(p.n_cu >= 1);
    CHECK(p.warp_size >= 1);
    CHECK_EQ(p.device_id, 0);
    if (rad::device_is_host()) {
        CHECK_EQ(p.is_host_backend, 1);
        CHECK_EQ(std::string(p.arch), std::string("host"));
    }
    /* Out of range is refused, not clamped: clamping a bad rank index would put two ranks on one
     * card. */
    CHECK(rad_dev_props(n, &p) < 0);
    CHECK(rad_dev_set(-1) < 0);
    CHECK_OK(rad_dev_set(0));
}

/* Chained launches are on only where the engine says the model's plugin measured a gain with its
 * drafter (rad_dev_chain_infer) and the backend is AQL, which writes the record a chained form
 * reads: on the host backend a plugin's ask leaves them off. Ends with them off again. */
TEST(chained_launches_follow_the_plugins_ask_on_the_aql_backend_only) {
    const bool aql = std::strcmp(rad::device_backend_name(), "aql") == 0;
    rad_dev_chain_infer(0);
    CHECK_EQ(rad_dev_chain_enabled(), 0);
    rad_dev_chain_infer(1);
    CHECK_EQ(rad_dev_chain_enabled(), aql ? 1 : 0);
    /* Their packets go unfenced only where the engine says every chained form fences itself (2),
     * and only where launches chain at all. */
    CHECK_EQ(rad_dev_chain_unfenced(), 0);
    rad_dev_chain_infer(2);
    CHECK_EQ(rad_dev_chain_enabled(), aql ? 1 : 0);
    CHECK_EQ(rad_dev_chain_unfenced(), aql ? 1 : 0);
    rad_dev_chain_infer(0);
    CHECK_EQ(rad_dev_chain_enabled(), 0);
    CHECK_EQ(rad_dev_chain_unfenced(), 0);
}

/* A thread that launched before the last unload must resolve fresh kernel objects on reuse. */
TEST(idle_card_reclaims_queues_and_reloads_kernel_code) {
    if (rad::device_is_host()) SKIP("requires hardware queues");
    REQUIRE_EQ(rad_dev_set(0), RAD_OK);
    for (int pass = 0; pass < 2; ++pass) {
        {
            Stream st;
            REQUIRE(st.s != nullptr);
            CHECK(!rad::dev_trim_idle(0));
            DevBuf<unsigned> x(64 * sizeof(unsigned), RAD_MEM_DEVICE);
            DevBuf<unsigned> seen(sizeof(unsigned), RAD_MEM_DEVICE);
            REQUIRE(x && seen);
            CHECK_OK(rad::aql::chain_probe(st.s, x, seen, 1, 1));
            unsigned got = 0;
            CHECK_OK(rad_memcpy_async(&got, seen, sizeof(got), st.s));
            CHECK_OK(rad_stream_sync(st.s));
            CHECK_EQ(got, 1u);
        }
        REQUIRE(rad::dev_trim_idle(0));
        int open = -1;
        rad::dev_stream_counts(0, &open, nullptr);
        CHECK_EQ(open, 0);
    }
}

/* A chained kernel reads behind its wait what the launch in front of it wrote, a value all its
 * lanes share included. The compiler loads such a value through the scalar data cache, which no
 * fence it emits empties: only the packet processor's acquire did, when the kernel was launched,
 * before the launch in front had written. A chained launch whose packet goes unfenced
 * (rad_dev_chain_infer(2)) must therefore empty that cache behind its wait (chain_kernel.h), or
 * every reader here sees the value the reader before it loaded: 1797 launches in 1800 did on an
 * R9700 before the wait emptied it. Behind a gate, so the card has the readers launched ahead of
 * the stores they wait for, as a played pass has them. */
TEST(a_chained_kernel_sees_a_shared_value_the_launch_in_front_wrote) {
    if (std::strcmp(rad::device_backend_name(), "aql") != 0) SKIP("launches chain on the AQL backend only");
    const unsigned pairs = 400, blocks = 256;
    Stream st;
    DevBuf<unsigned> x(64 * sizeof(unsigned), RAD_MEM_DEVICE);
    DevBuf<unsigned> seen((int64_t)pairs * blocks * sizeof(unsigned), RAD_MEM_DEVICE);
    REQUIRE(x && seen);
    std::vector<unsigned> got((size_t)pairs * blocks);
    for (int fenced = 0; fenced < 2; ++fenced) {
        /* 2: the packets go unfenced, as an engine whose libraries fence in the kernel issues
         * them. 1: they keep the packet processor's fences, and the readers must see the same. */
        rad_dev_chain_infer(fenced ? 1 : 2);
        CHECK_OK(rad_memset_async(x, 0, 64 * sizeof(unsigned), st.s));
        CHECK_OK(rad_memset_async(seen, 0, (int64_t)pairs * blocks * sizeof(unsigned), st.s));
        CHECK_OK(rad_stream_sync(st.s));
        void* gate = nullptr;
        REQUIRE_EQ(rad_stream_gate(st.s, &gate), RAD_OK);
        REQUIRE(rad_gate_room(st.s) >= (int64_t)2 * pairs);
        CHECK_OK(rad::aql::chain_probe(st.s, x, seen, pairs, blocks));
        CHECK_OK(rad_gate_open(gate));
        CHECK_OK(rad_stream_sync(st.s));
        CHECK_OK(rad_memcpy_async(got.data(), seen, (int64_t)pairs * blocks * sizeof(unsigned), st.s));
        CHECK_OK(rad_stream_sync(st.s));
        int64_t stale = 0;
        for (unsigned i = 0; i < pairs; ++i)
            for (unsigned b = 0; b < blocks; ++b) stale += got[(size_t)i * blocks + b] != i + 1u;
        CHECK_EQ(stale, 0);
    }
    rad_dev_chain_infer(0);
}

/* A chained launch reads its own arguments and its chain record from a slot of the argument ring
 * that the host wrote and that another launch read a lap of the ring ago; the L2 still holds what
 * that launch read. Only a system-scope acquire of the packet processor's makes the card forget
 * it: the one the ring asks for every half lap, which a chained packet keeps while it goes
 * without every other. Three laps of launches that each store where their own arguments say,
 * with no host wait between them: without that acquire every launch past the first lap stores
 * where the launch a lap before did (as they do on a prefetch stream, which never takes one and
 * counts on the pass beside it to have turned the L2 over). */
/* The prefetch stream (rad_xp_stream_create, agent-scope acquires) also reads its own arguments
 * from a host-written ring: across three laps every launch must see its own slot. */
static void check_chain_marks(RadStream s, unsigned n, int infer_mode) {
    DevBuf<unsigned> seen((int64_t)n * sizeof(unsigned), RAD_MEM_DEVICE);
    REQUIRE(!!seen);
    std::vector<unsigned> got(n);
    rad_dev_chain_infer(infer_mode);
    CHECK_OK(rad_memset_async(seen, 0, (int64_t)n * sizeof(unsigned), s));
    CHECK_OK(rad_stream_sync(s));
    CHECK_OK(rad::aql::chain_marks(s, seen, n));
    CHECK_OK(rad_stream_sync(s));
    CHECK_OK(rad_memcpy_async(got.data(), seen, (int64_t)n * sizeof(unsigned), s));
    CHECK_OK(rad_stream_sync(s));
    unsigned wrong = 0;
    for (unsigned i = 0; i < n; ++i) wrong += got[i] != i + 1u;
    CHECK_EQ(wrong, 0u);
}

TEST(a_prefetch_stream_launch_reads_its_own_arguments_after_the_ring_has_lapped) {
    if (std::strcmp(rad::device_backend_name(), "aql") != 0) SKIP("the prefetch stream is an AQL stream");
    RadStream xs = nullptr;
    if (rad_xp_stream_create(&xs) != RAD_OK || !xs) SKIP("no prefetch stream on this device");
    check_chain_marks(xs, 3 * 4096 + 517, 1);
    rad_dev_chain_infer(0);
    rad_stream_destroy(xs);
}

TEST(a_chained_launch_reads_its_own_arguments_after_the_ring_has_lapped) {
    if (std::strcmp(rad::device_backend_name(), "aql") != 0) SKIP("launches chain on the AQL backend only");
    Stream st;
    for (int fenced = 0; fenced < 2; ++fenced)
        check_chain_marks(st.s, 3 * 4096 + 517, fenced ? 1 : 2);
    rad_dev_chain_infer(0);
}

/* The host writes a launch's arguments and chain record into VRAM through the BAR, and the card's
 * host data path keeps such a write until it is flushed (aql.cpp, host_writes_out). A launch the
 * card starts within a microsecond or two of its doorbell otherwise reads the slot as it was. What
 * it reads first is its chain record, so that is what this asks every launch for, on every card:
 * a lap of card-side copies with chaining off leaves every slot with their arguments and a record
 * no kernel accepts; then the same copies chained and 50 us apart, the host quiet between them as
 * the mover is between the copies of a loan recall, each saying whether it found a record. One
 * that does not would count nothing and stall the queue; the probe counts for it. With the
 * packets unacquired and with the packet processor's acquire on them. */
TEST(a_copy_issued_after_a_pause_finds_the_record_written_for_it) {
    if (std::strcmp(rad::device_backend_name(), "aql") != 0) SKIP("the AQL backend's argument ring");
    const unsigned lap = 4096 + 64, words = 8192;
    const int64_t bytes = 256 * 1024;
    for (int card = 0; card < rad_dev_count(); ++card) {
        REQUIRE_EQ(rad_dev_set(card), RAD_OK);
        DevBuf<unsigned> seen((int64_t)words * sizeof(unsigned), RAD_MEM_DEVICE);
        DevBuf<uint8_t> src(bytes, RAD_MEM_DEVICE), dst(bytes, RAD_MEM_DEVICE);
        REQUIRE(seen && src && dst);
        std::vector<unsigned> got(words);
        for (int fenced = 0; fenced < 2; ++fenced) {
            /* Without the flush four runs in five of this many found unacquired launches that
             * had read the old slot on an R9700, a few or tens of them at a time. */
            const unsigned n = fenced ? 1500 : 6000;
            Stream st;
            rad_dev_chain_infer(0);
            CHECK_OK(rad::aql::chain_asks(st.s, src, dst, (uint64_t)bytes, seen, lap));
            CHECK_OK(rad_memset_async(seen, 0, (int64_t)words * sizeof(unsigned), st.s));
            CHECK_OK(rad_stream_sync(st.s));
            rad_dev_chain_infer(fenced ? 1 : 2);
            /* A card that keeps its argument ring in pinned host memory does not chain, and this
             * asks what a chained launch finds: there is none to ask. */
            if (!rad::aql::chains(st.s))
                SKIP("the card keeps kernel arguments in host memory, where launches do not chain");
            for (unsigned i = 0; i < n; ++i) {
                /* In runs of eight with a host wait between them, as a recall ends in one. */
                if (i % 8 == 0) CHECK_OK(rad_stream_sync(st.s));
                const auto t0 = std::chrono::steady_clock::now();
                while (std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(50)) {}
                CHECK_OK(rad::aql::chain_asks(st.s, src, dst, (uint64_t)bytes, seen + i, 1));
            }
            CHECK_OK(rad_stream_sync(st.s));
            CHECK_OK(rad_memcpy_async(got.data(), seen, (int64_t)words * sizeof(unsigned), st.s));
            CHECK_OK(rad_stream_sync(st.s));
            /* A launch that read the slot as the lap left it stores where that launch did. */
            unsigned without = 0, missing = 0;
            for (unsigned i = 0; i < words; ++i) {
                without += (got[i] & 0x80000000u) != 0;
                missing += i < n && got[i] != 1u;
            }
            CHECK_EQ(without, 0u);
            CHECK_EQ(missing, 0u);
        }
        rad_dev_chain_infer(0);
    }
    rad_dev_set(0);
}

/* A tape dispatch of a chain-capable (r4dchain*) kernel that is NOT chained at launch time (for
 * example because kFenceReleaseSystem is set on a peer collective like
 * r2d_r4dchain_ar_twoshot_wide_exact or a host-pinned memset/copy) still reads RAD_CHAIN_KARG_OFF
 * in its recycled argument ring slot. On tape playback, PlayRun::put() must clear that slot's
 * tail even though r.chain == 0; otherwise a stale valid RadChainRec from a prior ring lap lets
 * the kernel increment *s->chain_ctr without s->chain_issued advancing, so later chained kernels
 * skip their waits. */
TEST(a_tape_nonchained_r4dchain_clears_recycled_chain_record) {
    if (std::strcmp(rad::device_backend_name(), "aql") != 0) SKIP("launches chain on the AQL backend only");
    constexpr unsigned kLap = 4096 + 64;
    constexpr int64_t kFillBytes = 256 * 1024;
    constexpr unsigned kPairs = 32, kBlocks = 64;
    for (int fenced = 0; fenced < 2; ++fenced) {
        Stream st;
        rad_dev_chain_infer(fenced ? 1 : 2);
        if (!rad::aql::chains(st.s)) {
            rad_dev_chain_infer(0);
            SKIP("the card keeps kernel arguments in host memory, where launches do not chain");
        }
        DevBuf<unsigned> prime((int64_t)kLap * sizeof(unsigned), RAD_MEM_DEVICE);
        DevBuf<uint8_t> dev_buf(kFillBytes, RAD_MEM_DEVICE);
        DevBuf<uint8_t> host_buf(kFillBytes, RAD_MEM_HOST_PINNED);
        DevBuf<unsigned> x(64 * sizeof(unsigned), RAD_MEM_DEVICE);
        DevBuf<unsigned> seen((int64_t)kPairs * kBlocks * sizeof(unsigned), RAD_MEM_DEVICE);
        REQUIRE(prime && dev_buf && host_buf && x && seen);

        /* Prime every slot of the 4096-entry argument ring with valid RadChainRecs. */
        CHECK_OK(rad::aql::chain_marks(st.s, prime, kLap));
        uint64_t iss0 = 0, ctr0 = 0;
        CHECK_OK(rad::aql::chain_counters(st.s, &iss0, &ctr0));
        CHECK(iss0 >= 4096u);
        CHECK_EQ(ctr0, iss0);

        CHECK_OK(rad::tape_begin());
        rad_dev_peer_launch(1);
        CHECK_OK(rad_memset_async(dev_buf, 0x5a, kFillBytes, st.s));
        rad_dev_peer_launch(0);
        CHECK_OK(rad_memset_async(host_buf, 0xa5, kFillBytes, st.s));
        CHECK_OK(rad::aql::chain_probe(st.s, x, seen, kPairs, kBlocks));
        rad::RadTape t = rad::tape_end(true);
        REQUIRE(t != nullptr);
        uint64_t iss1 = 0, ctr1 = 0;
        CHECK_OK(rad::aql::chain_counters(st.s, &iss1, &ctr1));
        CHECK_EQ(ctr1, iss1);
        CHECK(iss1 > iss0);

        std::vector<uint8_t> dev_got((size_t)kFillBytes);
        std::vector<unsigned> seen_got((size_t)kPairs * kBlocks);
        for (int play = 0; play < 16; ++play) {
            void* gate = nullptr;
            if (play == 15) {
                std::memset(host_buf, 0, (size_t)kFillBytes);
                CHECK_OK(rad_memset_async(dev_buf, 0, kFillBytes, st.s));
                CHECK_OK(rad_memset_async(x, 0, 64 * sizeof(unsigned), st.s));
                CHECK_OK(rad_memset_async(seen, 0, (int64_t)kPairs * kBlocks * sizeof(unsigned), st.s));
                CHECK_OK(rad_stream_sync(st.s));
                REQUIRE_EQ(rad_stream_gate(st.s, &gate), RAD_OK);
                REQUIRE(rad_gate_room(st.s) >= rad::tape_len(t));
            }
            CHECK_OK(rad::tape_play(t, 0, rad::tape_len(t)));
            if (gate) CHECK_OK(rad_gate_open(gate));
            if (play == 0 || play == 15) {
                uint64_t iss = 0, ctr = 0;
                CHECK_OK(rad::aql::chain_counters(st.s, &iss, &ctr));
                CHECK_EQ(ctr, iss);
            }
        }

        CHECK_OK(rad_memcpy_async(dev_got.data(), dev_buf, kFillBytes, st.s));
        CHECK_OK(rad_memcpy_async(seen_got.data(), seen, (int64_t)kPairs * kBlocks * sizeof(unsigned), st.s));
        CHECK_OK(rad_stream_sync(st.s));

        int64_t bad_host = 0, bad_dev = 0, stale = 0;
        for (int64_t i = 0; i < kFillBytes; ++i) {
            bad_host += host_buf[i] != 0xa5;
            bad_dev += dev_got[(size_t)i] != 0x5a;
        }
        for (unsigned i = 0; i < kPairs; ++i)
            for (unsigned b = 0; b < kBlocks; ++b)
                stale += seen_got[(size_t)i * kBlocks + b] != i + 1u;
        CHECK_EQ(bad_host, 0);
        CHECK_EQ(bad_dev, 0);
        CHECK_EQ(stale, 0);
        rad::tape_destroy(t);
    }
    rad_dev_peer_launch(0);
    rad_dev_chain_infer(0);
}

/* A tape of r4dchain* dispatches captured while chaining is off (r.chain == 0, r.k_chained == 1)
 * and replayed after chaining has been turned on and primed every ring slot must clear those
 * recycled slot tails and leave s->chain_issued and *s->chain_ctr untouched. */
TEST(a_tape_captured_unchained_r4dchain_clears_recycled_chain_record) {
    if (std::strcmp(rad::device_backend_name(), "aql") != 0) SKIP("launches chain on the AQL backend only");
    constexpr unsigned kLap = 4096 + 64;
    constexpr unsigned kMarks = 32;
    Stream st;
    DevBuf<unsigned> prime((int64_t)kLap * sizeof(unsigned), RAD_MEM_DEVICE);
    DevBuf<unsigned> marks((int64_t)kMarks * sizeof(unsigned), RAD_MEM_DEVICE);
    REQUIRE(prime && marks);

    rad_dev_chain_infer(0);
    CHECK_OK(rad::tape_begin());
    CHECK_OK(rad::aql::chain_marks(st.s, marks, kMarks));
    rad::RadTape t = rad::tape_end(true);
    CHECK_OK(rad_stream_sync(st.s));
    REQUIRE(t != nullptr);

    rad_dev_chain_infer(2);
    if (!rad::aql::chains(st.s)) {
        rad::tape_destroy(t);
        rad_dev_chain_infer(0);
        SKIP("the card keeps kernel arguments in host memory, where launches do not chain");
    }

    CHECK_OK(rad::aql::chain_marks(st.s, prime, kLap));
    CHECK_OK(rad_memset_async(marks, 0, (int64_t)kMarks * sizeof(unsigned), st.s));
    uint64_t iss0 = 0, ctr0 = 0;
    CHECK_OK(rad::aql::chain_counters(st.s, &iss0, &ctr0));
    CHECK(iss0 >= 4096u);
    CHECK_EQ(ctr0, iss0);
    for (int play = 0; play < 4; ++play) CHECK_OK(rad::tape_play(t, 0, rad::tape_len(t)));
    uint64_t iss1 = 0, ctr1 = 0;
    CHECK_OK(rad::aql::chain_counters(st.s, &iss1, &ctr1));
    CHECK_EQ(iss1, iss0);
    CHECK_EQ(ctr1, iss0);

    std::vector<unsigned> got(kMarks);
    CHECK_OK(rad_memcpy_async(got.data(), marks, (int64_t)kMarks * sizeof(unsigned), st.s));
    CHECK_OK(rad_stream_sync(st.s));
    unsigned wrong = 0;
    for (unsigned i = 0; i < kMarks; ++i) wrong += got[i] != i + 1u;
    CHECK_EQ(wrong, 0u);

    rad::tape_destroy(t);
    rad_dev_chain_infer(0);
}

/* An engine of more than one rank claims its cards (rad_dev_cards_claim). The claim that makes a
 * card shared returns only once everything issued on that card's queues before it has finished:
 * from then on no chained launch waits on the card behind a collective, and nothing issued under
 * the old rule is left. A backend that never launches ahead has nothing to wait for and accepts
 * any claim. */
TEST(a_claim_that_shares_a_card_returns_with_the_cards_queues_drained) {
    const bool aql = std::strcmp(rad::device_backend_name(), "aql") == 0;
    const int card = 0;
    CHECK_EQ(rad_dev_cards_claim(nullptr, 1, 1), RAD_E_INVAL);
    CHECK_EQ(rad_dev_cards_claim(&card, 0, 1), RAD_E_INVAL);
    CHECK_OK(rad_dev_set(card));
    const int64_t big = 256 << 20;
    Stream st;
    Event done;
    DevBuf<uint8_t> fat(big, RAD_MEM_DEVICE);
    REQUIRE(!!fat);
    CHECK_OK(rad_dev_cards_claim(&card, 1, 1));            /* the first engine: the card is its own */
    for (int k = 0; k < 24; ++k) CHECK_OK(rad_memset_async(fat, k, big, st.s));
    CHECK_OK(rad_event_record(done.e, st.s));
    CHECK_OK(rad_dev_cards_claim(&card, 1, 1));            /* a second: shared from here */
    if (aql) CHECK_EQ(rad_event_query(done.e), 1);
    CHECK_OK(rad_dev_cards_claim(&card, 1, 0));
    CHECK_OK(rad_dev_cards_claim(&card, 1, 0));
    CHECK_OK(rad_stream_sync(st.s));
}

TEST(host_vram_budget_comes_from_the_environment) {
    /* A real card reports its own VRAM. */
    if (!need_host_backend()) return;
    const char* old = std::getenv("RADIANCE_HOST_VRAM_MIB");
    const std::string saved = old ? old : "";

    setenv("RADIANCE_HOST_VRAM_MIB", "777", 1);
    RadDeviceProps p{};
    CHECK_OK(rad_dev_props(0, &p));
    CHECK_EQ(p.vram_bytes, (int64_t)777 << 20);

    unsetenv("RADIANCE_HOST_VRAM_MIB");
    CHECK_OK(rad_dev_props(0, &p));
    /* The default derives from physical RAM, so only a plausible lower bound can be checked. */
    CHECK(p.vram_bytes > (int64_t)64 << 20);

    if (!saved.empty()) setenv("RADIANCE_HOST_VRAM_MIB", saved.c_str(), 1);
}

/* ------------------------------------------------------------------ allocation */

TEST(alloc_free_roundtrip) {
    const int kinds[] = { RAD_MEM_DEVICE, RAD_MEM_HOST_PINNED, RAD_MEM_HOST, RAD_MEM_HOST_MAPPED };
    const int64_t n = 64 * 1024 + 17;   /* deliberately not a page multiple */

    for (int k : kinds) {
        void* p = rad_dev_alloc(n, k);
        CHECK(p != nullptr);
        if (!p) continue;

        /* Host-visible kinds are writable from here; a device allocation on a real card is not. */
        if (rad::device_is_host() || k != RAD_MEM_DEVICE) {
            auto* b = (uint8_t*)p;
            fill(b, n, (uint32_t)k + 5u);
            uint8_t expect[64];
            fill(expect, 64, (uint32_t)k + 5u);
            CHECK_EQ(std::memcmp(b, expect, 64), 0);
        }
        if (k == RAD_MEM_HOST_MAPPED) {
            /* The zero-copy site of spec §5.1: one allocation, addressable from both sides. */
            CHECK(rad_dev_host_ptr(p) != nullptr);
            CHECK(rad_dev_device_ptr(p) != nullptr);
            /* Invariant: both views are the same address on every backend. Ctx::bind_buffers
             * stores one base pointer per buffer, and the host activation arena is
             * RAD_MEM_HOST_MAPPED so a host-site op and a device kernel share it. HIP's unified
             * addressing guarantees this; where it fails, Ctx refuses to start. */
            CHECK_EQ(rad_dev_host_ptr(p), rad_dev_device_ptr(p));
            CHECK_EQ(rad_dev_host_ptr(p), p);
        }
        /* Host-visible allocations are page-aligned, so a pinned buffer can be an O_DIRECT target
         * with no bounce (directio.h). A device allocation only needs RAD_ALIGN_SUB, the
         * container's sub-block. */
        CHECK_EQ((uintptr_t)p % (k == RAD_MEM_DEVICE && !rad::device_is_host() ? 256u : 4096u), 0u);
        rad_dev_free(p, k);
    }

    CHECK(rad_dev_alloc(0, RAD_MEM_HOST) == nullptr);
    CHECK(rad_dev_alloc(-1, RAD_MEM_HOST) == nullptr);
    CHECK(rad_dev_alloc(16, 99) == nullptr);
    rad_dev_free(nullptr, RAD_MEM_HOST);   /* must not fault */
    CHECK(rad_dev_host_ptr(nullptr) == nullptr);
}

/* A kernel library's free hook (rad_plugin_freed) is registered by every registry that loads the
 * library and goes with the last of them: a library closed and opened again can sit at another
 * address, and a hook left behind called into memory nothing mapped. */
namespace {
std::atomic<int> g_hook_calls{0};
void count_free(const void*, int64_t) { ++g_hook_calls; }
}  // namespace

TEST(a_free_hook_goes_with_its_last_registration) {
    auto one_free = [] {
        void* p = rad_dev_alloc(4096, RAD_MEM_DEVICE);
        REQUIRE(p != nullptr);
        rad_dev_free(p, RAD_MEM_DEVICE);
    };
    rad::rad_dev_on_free(count_free);
    rad::rad_dev_on_free(count_free);
    one_free();
    CHECK_EQ(g_hook_calls.load(), 1);
    rad::rad_dev_off_free(count_free);
    one_free();
    CHECK_EQ(g_hook_calls.load(), 2);
    rad::rad_dev_off_free(count_free);
    one_free();
    CHECK_EQ(g_hook_calls.load(), 2);
    rad::rad_dev_off_free(count_free);   /* one too many: nothing to take back */
}

/* A pinned range larger than one pin is locked in pieces (core/device/aql.cpp, pin_pieces),
 * invisibly above the device layer: one base, every byte at the same address on the card, and
 * copies and fills across a piece boundary land whole. A fill of pageable memory is refused, so the
 * fill also checks no piece is treated as pageable. 2.5 GiB is a single-pin size an Intel VT-d host
 * refused; the crossed boundaries are whole GiBs. Under HSA_USE_SVM=0 (ctest's device_test_nosvm)
 * the range is one host-pool allocation and the same checks apply. */
TEST(a_pinned_range_larger_than_one_pin_is_one_range_on_the_card) {
    const int64_t gib = (int64_t)1 << 30;
    const int64_t n = 5 * (gib / 2) + 4096 + 17;
    const int64_t w = 8 << 20;
    Stream st;
    DevBuf<uint8_t> h(n, RAD_MEM_HOST_MAPPED);
    DevBuf<uint8_t> d(w, RAD_MEM_DEVICE);
    REQUIRE(h != nullptr);
    REQUIRE(d != nullptr);
    /* The host backend resolves only an allocation's base; interior addresses are checked on a
     * card only. */
    CHECK_EQ(rad_dev_device_ptr(h), (void*)h);
    if (!rad::device_is_host())
        for (int64_t off : { gib - 1, gib, 2 * gib - 4096, 2 * gib, n - 1 })
            CHECK_EQ(rad_dev_device_ptr(h + off), (void*)(h + off));

    std::string expect((size_t)w, '\0');
    for (int64_t b : { gib, 2 * gib }) {
        uint8_t* span = h + b - w / 2;
        fill(span, w, (uint32_t)(b >> 20));
        std::memcpy(expect.data(), span, (size_t)w);
        CHECK_OK(rad_memcpy_async(d, span, w, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        std::memset(span, 0, (size_t)w);
        CHECK_OK(rad_memcpy_async(span, d, w, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        CHECK_EQ(std::memcmp(span, expect.data(), (size_t)w), 0);
        CHECK_OK(rad_memset_async(span, 0xA5, w, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        CHECK(span[0] == 0xA5 && span[w / 2 - 1] == 0xA5 && span[w / 2] == 0xA5 && span[w - 1] == 0xA5);
    }
}

/* A device allocation the card cannot take is an error, even after a queue was destroyed. ROCm
 * 7.2's runtime handles a driver-refused VRAM allocation by walking every queue the process ever
 * created, destroyed ones included, and segfaults; the backend refuses such a request itself
 * (core/device/aql.cpp, "the room check"). The test destroys a stream first, then asks for the
 * whole card: more than the driver has left, but not more than one allocation may be, so without
 * the check it would reach the driver. */
TEST(an_allocation_the_card_cannot_take_is_refused_after_a_queue_was_destroyed) {
    if (rad::device_is_host()) SKIP("a card only");
    { Stream st; CHECK(st.s != nullptr); }
    RadDeviceProps p{};
    CHECK_OK(rad_dev_props(0, &p));
    void* d = rad_dev_alloc(p.vram_bytes, RAD_MEM_DEVICE);
    CHECK(d == nullptr);
    const char* why = rad_dev_last_error();
    CHECK(std::strstr(why, "on card 0: the driver has") != nullptr);
    CHECK(std::strstr(why, "this process") != nullptr);
    if (d) rad_dev_free(d, RAD_MEM_DEVICE);

    /* The card still serves an allocation it can take. */
    void* ok = rad_dev_alloc(8 << 20, RAD_MEM_DEVICE);
    CHECK(ok != nullptr);
    rad_dev_free(ok, RAD_MEM_DEVICE);
}

TEST(device_allocation_moves_vram_free) {
    /* On a card, other processes move it too. */
    if (!need_host_backend()) return;
    RadDeviceProps before{}, during{};
    CHECK_OK(rad_dev_props(0, &before));
    const int64_t n = 32 << 20;
    void* p = rad_dev_alloc(n, RAD_MEM_DEVICE);
    CHECK(p != nullptr);
    CHECK_OK(rad_dev_props(0, &during));
    /* The host backend must track vram_free, or a plan that overcommits a real card would pass
     * here. */
    CHECK_EQ(before.vram_free - during.vram_free, n);
    rad_dev_free(p, RAD_MEM_DEVICE);
    CHECK_OK(rad_dev_props(0, &during));
    CHECK_EQ(before.vram_free, during.vram_free);
}

/* ------------------------------------------------------------------ transfers */

TEST(memcpy_async_then_stream_sync) {
    const int64_t n = 4 << 20;
    Stream st;
    CHECK(st.s != nullptr);

    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(n, RAD_MEM_HOST);
    REQUIRE(src && dst);

    fill(src, n, 0xC0FFEEu);
    std::memset(dst, 0, (size_t)n);

    CHECK_OK(rad_memcpy_async(dst, src, n, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(std::memcmp(dst, src, (size_t)n), 0);

    /* Zero bytes is a no-op, not an error, so callers need no branch for an empty span. */
    CHECK_OK(rad_memcpy_async(dst, src, 0, st.s));
}

/* A list copy hands many copies to the card's DMA engine at once, so errors appear at segment
 * boundaries: a copy offset, short, or overrunning its neighbour. Dozens of copies, 16 B to ~200
 * KiB, sources out of order, destinations separated by sentinel gaps, odd lengths and unaligned
 * sources; the result is read back by an ordinary copy on the same stream, which must wait for the
 * list. */
TEST(memcpy_list_async_copies_every_segment_and_nothing_else) {
    const int nseg = 77;
    const int64_t gap = 48, slab = 16 << 20;
    Stream st;
    DevBuf<uint8_t> src(slab, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dev(slab, RAD_MEM_DEVICE);
    DevBuf<uint8_t> back(slab, RAD_MEM_HOST_PINNED);
    REQUIRE(src && dev && back);
    fill(src, slab, 0x5EC5u);

    std::vector<RadCopySeg> segs;
    std::vector<int64_t> s_off, d_off, len;
    int64_t d = 0, s = slab;
    for (int i = 0; i < nseg; ++i) {
        int64_t n = 16 * (1 + (int64_t)((i * 2654435761u) % 13000));   /* 16 B .. ~200 KiB */
        if (i % 19 == 7) n += 5;                                       /* an odd length */
        s -= n + 64;                                                   /* sources backwards */
        if (i % 23 == 11) s -= 4;                                      /* an unaligned source */
        s_off.push_back(s);
        d_off.push_back(d);
        len.push_back(n);
        d = (d + n + gap + 15) & ~(int64_t)15;
    }
    CHECK(s > 0 && d < slab);
    CHECK_OK(rad_memset_async(dev, 0xA7, slab, st.s));
    for (int i = 0; i < nseg; ++i) segs.push_back(RadCopySeg{src + s_off[i], dev + d_off[i], len[i]});
    segs.push_back(RadCopySeg{src, dev, 0});                           /* nothing to copy */
    CHECK_OK(rad_memcpy_list_async(segs.data(), (int)segs.size(), 0, st.s));
    CHECK_OK(rad_memcpy_async(back, dev, slab, st.s));
    CHECK_OK(rad_stream_sync(st.s));

    int bad = 0, smashed = 0;
    for (int i = 0; i < nseg; ++i) {
        if (std::memcmp(back + d_off[i], src + s_off[i], (size_t)len[i]) != 0) ++bad;
        const int64_t end = i + 1 < nseg ? d_off[i + 1] : d;
        for (int64_t j = d_off[i] + len[i]; j < end; ++j)
            if (back[j] != 0xA7) { ++smashed; break; }
    }
    CHECK_EQ(bad, 0);
    CHECK_EQ(smashed, 0);
}

/* The DMA queue's ring wraps. Thousands of small-copy lists write several rings' worth of packets,
 * so lists straddle the wrap and wait behind a full ring; every copy must still land in place.
 * Every other list yields, so the gate's checks wrap too. */
TEST(memcpy_list_async_survives_its_ring_wrapping) {
    const int lists = 1500, per = 64;
    const int64_t each = 256, total = (int64_t)lists * per * each;
    Stream st;
    DevBuf<uint8_t> src(total, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dev(total, RAD_MEM_DEVICE);
    DevBuf<uint8_t> back(total, RAD_MEM_HOST_PINNED);
    REQUIRE(src && dev && back);
    fill(src, total, 0x3A11u);
    CHECK_OK(rad_memset_async(dev, 0, total, st.s));
    std::vector<RadCopySeg> segs((size_t)per);
    for (int k = 0; k < lists; ++k) {
        for (int i = 0; i < per; ++i) {
            const int64_t at = ((int64_t)k * per + i) * each;
            segs[(size_t)i] = RadCopySeg{src + (total - each - at), dev + at, each};   /* mirrored */
        }
        CHECK_OK(rad_memcpy_list_async(segs.data(), per, k & 1 ? RAD_COPY_YIELD : 0, st.s));
    }
    CHECK_OK(rad_memcpy_async(back, dev, total, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    int64_t bad = 0;
    for (int64_t at = 0; at < total; at += each)
        bad += std::memcmp(back + at, src + (total - each - at), (size_t)each) != 0;
    CHECK_EQ(bad, (int64_t)0);
}

/* List copies are coherent with the L2 both ways. A buffer small enough to stay in L2 is read by a
 * kernel, overwritten by a list, and read again on the same stream: the second read must see the
 * list's bytes, not stale lines. Conversely, a list copying to the host must read bytes a kernel
 * just wrote, still dirty in L2. Twelve rounds with new bytes; the inbound list yields, which
 * splits its copy into pieces that must join exactly. */
TEST(memcpy_list_async_is_ordered_against_the_l2_both_ways) {
    const int64_t n = 4 << 20;
    Stream st;
    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> back(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> a(n, RAD_MEM_DEVICE);
    DevBuf<uint8_t> b(n, RAD_MEM_DEVICE);
    REQUIRE(src && back && a && b);
    int stale = 0, lost = 0;
    for (int r = 0; r < 12; ++r) {
        fill(src, n, 0x1000u + (uint32_t)r);
        CHECK_OK(rad_memset_async(a, 0x40 + r, n, st.s));
        CHECK_OK(rad_memcpy_async(b, a, n, st.s));                  /* a's lines into the L2 */
        const RadCopySeg in{src, a, n};
        CHECK_OK(rad_memcpy_list_async(&in, 1, RAD_COPY_YIELD, st.s));   /* in pieces */
        CHECK_OK(rad_memcpy_async(b, a, n, st.s));                  /* must read the list's bytes */
        CHECK_OK(rad_memcpy_async(back, b, n, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        stale += std::memcmp(back, src, (size_t)n) != 0;

        CHECK_OK(rad_memset_async(b, 0x80 + r, n, st.s));          /* dirty in the L2 */
        const RadCopySeg out{b, back, n};
        CHECK_OK(rad_memcpy_list_async(&out, 1, 0, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        for (int64_t i = 0; i < n; i += 4093)
            if (back[i] != (uint8_t)(0x80 + r)) { ++lost; break; }
    }
    CHECK_EQ(stale, 0);
    CHECK_EQ(lost, 0);
}

/* A held link stops a yielding list until released. Stream `c` holds the link and waits on a long
 * chain of fills on `slow` before releasing, so a yielding list on `t` behind the hold finishes
 * only after the chain. Without the gate the 64 MiB list (a few ms) would finish well before the
 * fills (tens of ms). A backend without a DMA engine holds nothing and accepts a second hold. */
TEST(link_hold_stops_a_yielding_list_until_released) {
    const int64_t n = 64 << 20, big = 256 << 20;
    Stream c, t, slow;
    Event held, chain;
    CHECK_OK(rad_memcpy_list_async(nullptr, 0, 0, t.s));   /* the card's DMA queue, if it has one */
    CHECK_OK(rad_link_hold(c.s, 1));
    if (rad_link_hold(c.s, 1) == RAD_OK) return;   /* nothing to hold on this backend */
    (void)rad_dev_last_error();
    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(n, RAD_MEM_DEVICE);
    DevBuf<uint8_t> back(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> fat(big, RAD_MEM_DEVICE);
    CHECK(src && dst && back && fat);
    if (!src || !dst || !back || !fat) { (void)rad_link_hold(c.s, 0); return; }
    fill(src, n, 0x6A7Eu);
    for (int k = 0; k < 40; ++k) CHECK_OK(rad_memset_async(fat, k, big, slow.s));
    CHECK_OK(rad_event_record(chain.e, slow.s));
    CHECK_OK(rad_event_record(held.e, c.s));
    CHECK_OK(rad_event_wait(c.s, chain.e));
    CHECK_OK(rad_link_hold(c.s, 0));
    CHECK_EQ(rad_link_hold(c.s, 0), RAD_E_STATE);   /* a release must follow a hold */
    (void)rad_dev_last_error();

    CHECK_OK(rad_event_wait(t.s, held.e));
    const RadCopySeg seg{src, dst, n};
    CHECK_OK(rad_memcpy_list_async(&seg, 1, RAD_COPY_YIELD, t.s));
    CHECK_OK(rad_stream_sync(t.s));
    CHECK_EQ(rad_event_query(chain.e), 1);
    CHECK_OK(rad_memcpy_async(back, dst, n, t.s));
    CHECK_OK(rad_stream_sync(t.s));
    CHECK(std::memcmp(back, src, (size_t)n) == 0);
    CHECK_OK(rad_stream_sync(c.s));
    CHECK_OK(rad_stream_sync(slow.s));
}

/* A hold ended by the work it covered: a collective that knows when its peers' bytes have landed
 * decrements the gate word (rad_link_gate) itself, and the stream records mode 2, so no barrier
 * follows. The host plays the collective here: the word is odd while held and even once ended, a
 * yielding list behind it runs, and a second end is refused since nothing is held. */
TEST(link_gate_word_ends_a_hold_from_the_work_it_covers) {
    const int64_t n = 4 << 20;
    Stream c, t;
    CHECK_OK(rad_memcpy_list_async(nullptr, 0, 0, t.s));   /* the card's DMA queue, if it has one */
    volatile long long* g = (volatile long long*)rad_link_gate(c.s);
    if (!g) return;                                  /* nothing to hold on this backend */
    CHECK_OK(rad_link_hold(c.s, 1));
    CHECK_OK(rad_stream_sync(c.s));
    CHECK_EQ((int)(*g & 1), 1);
    *g = *g - 1;                                     /* what the launch does once its bytes land */
    CHECK_OK(rad_link_hold(c.s, 2));
    CHECK_EQ((int)(*g & 1), 0);
    CHECK_EQ(rad_link_hold(c.s, 2), RAD_E_STATE);
    (void)rad_dev_last_error();

    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(n, RAD_MEM_DEVICE);
    DevBuf<uint8_t> back(n, RAD_MEM_HOST_PINNED);
    REQUIRE(src && dst && back);
    fill(src, n, 0x9A7Eu);
    const RadCopySeg seg{src, dst, n};
    CHECK_OK(rad_memcpy_list_async(&seg, 1, RAD_COPY_YIELD, t.s));
    CHECK_OK(rad_memcpy_async(back, dst, n, t.s));
    CHECK_OK(rad_stream_sync(t.s));
    CHECK(std::memcmp(back, src, (size_t)n) == 0);
}

/* Concurrent link holds across two streams on the same card must not fail the second stream with
 * RAD_E_STATE or leave the card's parity gate odd. */
TEST(link_hold_concurrent_streams_keep_gate_even) {
    const int64_t n = 4 << 20;
    Stream a, b, t;
    CHECK_OK(rad_memcpy_list_async(nullptr, 0, 0, t.s));
    if (!rad_link_gate(a.s)) return;                 /* nothing to hold on this backend */
    CHECK_EQ(rad_link_hold(a.s, 1), RAD_OK);
    CHECK_EQ(rad_link_hold(a.s, 1), RAD_E_STATE);    /* same-stream double hold still refused */
    (void)rad_dev_last_error();
    const int hb = rad_link_hold(b.s, 1);            /* second stream piggybacks without error */
    CHECK(hb > 0);
    CHECK_EQ(rad_link_hold(b.s, 1), RAD_E_STATE);    /* same-stream double hold on b refused */
    (void)rad_dev_last_error();
    CHECK_OK(rad_link_hold(a.s, 0));                 /* release primary first */
    CHECK_OK(rad_link_hold(b.s, 0));                 /* release secondary after */
    CHECK_EQ(rad_link_hold(b.s, 0), RAD_E_STATE);
    (void)rad_dev_last_error();

    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(n, RAD_MEM_DEVICE);
    DevBuf<uint8_t> back(n, RAD_MEM_HOST_PINNED);
    REQUIRE(src && dst && back);
    fill(src, n, 0x3C71u);
    const RadCopySeg seg{src, dst, n};
    CHECK_OK(rad_memcpy_list_async(&seg, 1, RAD_COPY_YIELD, t.s));
    CHECK_OK(rad_memcpy_async(back, dst, n, t.s));
    CHECK_OK(rad_stream_sync(t.s));
    CHECK(std::memcmp(back, src, (size_t)n) == 0);
    CHECK_OK(rad_stream_sync(a.s));
    CHECK_OK(rad_stream_sync(b.s));
}

/* rad_memcpy_list_event: the copies go behind the events given and every `done` event completes once
 * they have landed, while the stream named gets nothing to wait for. The source is written behind a
 * closed gate, so a list that did not wait would copy the old bytes. `ready` releases at system
 * scope: the engine reads what a kernel wrote. */
TEST(memcpy_list_event_is_ordered_by_its_events) {
    const int64_t n = rad::device_is_host() ? 64 << 10 : 8 << 20;
    DevBuf<uint8_t> want(n, RAD_MEM_HOST_PINNED), src(n, RAD_MEM_HOST_PINNED),
        dst(n, RAD_MEM_DEVICE), seen(n, RAD_MEM_HOST_PINNED);
    REQUIRE(want && src && dst && seen);
    fill(want, n, 0x1E57u);
    std::memset(src, 0, (size_t)n);
    std::memset(seen, 0, (size_t)n);
    Stream c, t, r;
    RadEvent ready = nullptr, probe = nullptr, done[2] = {nullptr, nullptr};
    REQUIRE_EQ(rad_event_create_as(&ready, 0), RAD_OK);
    REQUIRE_EQ(rad_event_create_local(&probe), RAD_OK);
    for (RadEvent& e : done) REQUIRE_EQ(rad_event_create_local(&e), RAD_OK);
    void* gate = nullptr;
    if (!rad::device_is_host()) REQUIRE_EQ(rad_stream_gate(c.s, &gate), RAD_OK);
    CHECK_OK(rad_memcpy_async(src, want, n, c.s));
    CHECK_OK(rad_event_record(ready, c.s));
    const RadCopySeg seg{src, dst, n};
    CHECK_OK(rad_memcpy_list_event(&seg, 1, 0, &ready, 1, done, 2, t.s));
    CHECK_OK(rad_event_record(probe, t.s));               /* the list is not ahead of this */
    CHECK_OK(rad_event_wait(r.s, done[1]));               /* a reader goes behind `done` */
    CHECK_OK(rad_memcpy_async(seen, dst, n, r.s));
    if (gate) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        for (RadEvent e : done) CHECK_EQ(rad_event_query(e), 0);
        if (rad::aql::copy_lists_on_engine(0)) CHECK_EQ(rad_event_query(probe), 1);   /* no wait on `t` */
        CHECK_OK(rad_gate_open(gate));
    }
    CHECK_OK(rad_stream_sync(t.s));
    CHECK_OK(rad_stream_sync(r.s));
    CHECK_OK(rad_stream_sync(c.s));
    for (RadEvent e : done) CHECK_EQ(rad_event_query(e), 1);
    CHECK(std::memcmp(seen, want, (size_t)n) == 0);
    rad_event_destroy(ready);
    rad_event_destroy(probe);
    for (RadEvent e : done) rad_event_destroy(e);
}

/* rad_xp_after: a list put on the prefetch queue afterwards waits for the event, here behind a
 * closed gate, and runs once it completes; the stream the event is on holds no extra wait. */
TEST(xp_after_holds_later_prefetch_lists_behind_an_event) {
    if (rad::device_is_host()) SKIP("a card only");
    if (!rad_xp_supported(0)) SKIP("no prefetch DMA queue on this card");
    constexpr int64_t kBytes = 64 << 10;
    Stream c;
    DevBuf<uint8_t> src(kBytes, RAD_MEM_HOST_PINNED), dst(kBytes, RAD_MEM_HOST_PINNED),
                    word(64, RAD_MEM_HOST_PINNED);
    REQUIRE(src && dst && word);
    fill(src, kBytes, 0xAF7u);
    std::memset(dst, 0, (size_t)kBytes);
    *(volatile uint32_t*)word.p = 1u;
    RadEvent ev = nullptr;
    REQUIRE_EQ(rad_event_create_local(&ev), RAD_OK);
    void* gate = nullptr;
    REQUIRE_EQ(rad_stream_gate(c.s, &gate), RAD_OK);
    CHECK_OK(rad_event_record(ev, c.s));
    CHECK_OK(rad_xp_after(0, ev));
    const uint64_t s64 = (uint64_t)(uintptr_t)src.p, d64 = (uint64_t)(uintptr_t)dst.p, n64 = kBytes;
    CHECK_OK(rad_xp_list(0, nullptr, 1, &s64, &d64, &n64, (uint32_t*)word.p, 0, RAD_XP_NO_YIELD));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK_EQ(*(volatile uint32_t*)word.p, 1u);
    CHECK_OK(rad_gate_open(gate));
    const auto t0 = std::chrono::steady_clock::now();
    while (*(volatile uint32_t*)word.p != 0u &&
           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5))
        std::this_thread::yield();
    CHECK_EQ(*(volatile uint32_t*)word.p, 0u);
    CHECK(std::memcmp(dst.p, src.p, (size_t)kBytes) == 0);
    CHECK_OK(rad_stream_sync(c.s));
    rad_event_destroy(ev);
}

/* The same events recorded over and over, as the prefill stager does, thousands of lists deep:
 * every signal the engine polls or completes goes back to the pool and out again. A signal reused
 * too early hangs the queue; a list run too early leaves a stale value. */
TEST(memcpy_list_event_reuses_its_events) {
    const int64_t n = 4096;
    /* The reuse is the card's; the host backend only has to run the path. */
    const int rounds = rad::device_is_host() ? 100 : 20000;
    DevBuf<uint32_t> src(n, RAD_MEM_HOST_PINNED), dst(n, RAD_MEM_DEVICE), out(rounds * 4, RAD_MEM_HOST_PINNED);
    REQUIRE(src && dst && out);
    std::memset(out, 0, (size_t)rounds * 4);
    Stream c, t;
    RadEvent ready = nullptr, done = nullptr;
    REQUIRE_EQ(rad_event_create_as(&ready, 0), RAD_OK);
    REQUIRE_EQ(rad_event_create_local(&done), RAD_OK);
    for (int k = 0; k < rounds; ++k) {
        CHECK_OK(rad_memset_async(src, k & 0xFF, n, c.s));
        CHECK_OK(rad_event_record(ready, c.s));
        const RadCopySeg seg{src, dst, n};
        CHECK_OK(rad_memcpy_list_event(&seg, 1, 0, &ready, 1, &done, 1, t.s));
        CHECK_OK(rad_event_wait(c.s, done));
        CHECK_OK(rad_memcpy_async(out + k, dst, 4, c.s));
        if (k % 1000 == 999) CHECK_OK(rad_stream_sync(c.s));
    }
    CHECK_OK(rad_stream_sync(c.s));
    CHECK_OK(rad_stream_sync(t.s));
    int wrong = 0;
    for (int k = 0; k < rounds; ++k) wrong += out[k] != 0x01010101u * (uint32_t)(k & 0xFF);
    CHECK_EQ(wrong, 0);
    rad_event_destroy(ready);
    rad_event_destroy(done);
}

TEST(memset_async) {
    const int64_t n = 1 << 20;
    Stream st;
    /* Pinned, not RAD_MEM_HOST: rad_memset_async needs a device-accessible destination, and
     * hipMemsetAsync refuses pageable memory. The host backend cannot reproduce that refusal, so a
     * pageable target here would pass code that fails on a card. See core/device/device.h. */
    DevBuf<uint8_t> p(n, RAD_MEM_HOST_PINNED);
    REQUIRE(p != nullptr);

    std::memset(p, 0, (size_t)n);
    CHECK_OK(rad_memset_async(p, 0x5A, n, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    bool all = true;
    for (int64_t i = 0; i < n; ++i) if (p[i] != 0x5A) { all = false; break; }
    CHECK(all);

    /* Only the low byte of `value` is written, matching hipMemsetAsync and memset. */
    CHECK_OK(rad_memset_async(p, 0x1FF, n, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ((int)p[0], 0xFF);
    CHECK_EQ((int)p[n - 1], 0xFF);
}

TEST(memset_of_pageable_host_memory_is_refused_on_a_card) {
    /* The one documented asymmetry between backends. On a card the destination must be
     * device-accessible and RAD_MEM_HOST is not; on the host backend every kind is the same
     * memory, so nothing is refused. */
    Stream st;
    DevBuf<uint8_t> p(4096, RAD_MEM_HOST);
    REQUIRE(p != nullptr);
    int s = rad_memset_async(p, 0, 4096, st.s);
    if (rad::device_is_host()) {
        CHECK_OK(s);
        CHECK_OK(rad_stream_sync(st.s));
    } else {
        CHECK_EQ(s, RAD_E_UNSUPPORTED);
        CHECK(std::strstr(rad_dev_last_error(), "device-accessible") != nullptr);
    }
}

TEST(memcpy_2d_respects_the_pitch) {
    /* A KV block's rows are strided by the pool's pitch, so the padding between rows belongs to
     * someone else and must survive the copy. */
    const int64_t W = 48, H = 7, DP = 64, SP = 55;
    Stream st;
    DevBuf<uint8_t> s(SP * H, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> d(DP * H, RAD_MEM_HOST_PINNED);
    REQUIRE(s && d);

    fill(s, SP * H, 0xBEEF);
    CHECK_OK(rad_memset_async(d, 0xCC, DP * H, st.s));
    CHECK_OK(rad_memcpy_2d_async(d, DP, s, SP, W, H, st.s));
    CHECK_OK(rad_stream_sync(st.s));

    bool rows_ok = true, pad_ok = true;
    for (int64_t r = 0; r < H; ++r) {
        if (std::memcmp(d + r * DP, s + r * SP, (size_t)W) != 0) rows_ok = false;
        for (int64_t c = W; c < DP; ++c) if (d[r * DP + c] != 0xCC) pad_ok = false;
    }
    CHECK(rows_ok);
    CHECK(pad_ok);

    /* A pitch shorter than the row is a caller bug and is refused, not clamped. */
    CHECK(rad_memcpy_2d_async(d, W - 1, s, SP, W, H, st.s) < 0);
}

/* ------------------------------------------------------------------ the converting copy */

/* f32 values that exercise every branch of the conversions: signed zeros, infinities, a NaN,
 * values either side of f16's largest finite value and of its least normal, ties that round to
 * even in bf16 and f16, subnormals of both, and then random bit patterns across the whole range. */
static std::vector<float> cvt_values(int64_t n) {
    const uint32_t edges[] = {
        0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00001u, 0xffa00000u,
        0x477fe000u, 0x477fefffu, 0x477ff000u, 0x477ff001u, 0x47800000u, 0xc77ff000u,
        0x7f7fffffu, 0x38800000u, 0x387fffffu, 0x33800000u, 0x33000000u, 0x33000001u,
        0x32ffffffu, 0x00000001u, 0x3f808000u, 0x3f818000u, 0x3f800fffu, 0x3f801000u,
        0x3f803000u, 0x7f7f8000u, 0x3dcccccdu, 0xbdcccccdu, 0x3a83126fu, 0xb8d1b717u };
    std::vector<float> v;
    for (uint32_t u : edges) v.push_back(__builtin_bit_cast(float, u));
    uint32_t x = 0x1234567u;
    while ((int64_t)v.size() < n) {
        x = x * 1664525u + 1013904223u;
        /* Half arbitrary bit patterns, half O(0.01..10) values like a recurrent state's. */
        const float f = (v.size() & 1) ? __builtin_bit_cast(float, x)
                                       : ((float)(int32_t)x / 2147483648.0f) * 10.0f;
        v.push_back(f);
    }
    return v;
}

static uint16_t want_narrow(float f, int dt) {
    if (dt == RAD_BF16) return rad_f32_to_bf16(f);
    /* rad_f32_to_f16 rounds past 65504 to an infinity; the converting copy saturates instead. */
    const uint16_t h = rad_f32_to_f16(f);
    return std::isfinite(f) && (h & 0x7fffu) == 0x7c00u ? (uint16_t)((h & 0x8000u) | 0x7bffu) : h;
}

static float want_widen(uint16_t h, int dt) {
    return dt == RAD_BF16 ? rad_bf16_to_f32(h) : rad_f16_to_f32(h);
}

/* f32 rows out to a narrow form and back, through device memory, each row at its own pitch, against
 * abi/rad_plugin.h's conversions bit for bit: what the card's kernel stores must be what the host
 * backend stores, since a snapshot is written on one and read back by the same arithmetic. A row of
 * a multiple of 8 elements on 16-byte pitches takes the card's vector form; 13 elements on odd
 * pitches its element form. The bytes between rows are someone else's and survive. */
TEST(a_converting_copy_rounds_as_the_abi_conversions_do) {
    Stream st;
    for (const int dt : { (int)RAD_BF16, (int)RAD_F16 }) {
        /* n, rows, the f32 pitch and the narrow pitch */
        using Shape = std::tuple<int64_t, int64_t, int64_t, int64_t>;
        for (const auto& [n, h, sp, np] :
             std::vector<Shape>{ { 256, 9, 256 * 4 + 32, 256 * 2 + 16 },
                                 { 13, 7, 13 * 4 + 12, 13 * 2 + 6 } }) {
            const std::vector<float> v = cvt_values(n * h);
            DevBuf<uint8_t> src(sp * h, RAD_MEM_HOST_PINNED);
            DevBuf<uint8_t> mid(np * h, RAD_MEM_DEVICE);
            DevBuf<uint8_t> narrow(np * h, RAD_MEM_HOST_PINNED);
            DevBuf<uint8_t> back(sp * h, RAD_MEM_HOST_PINNED);
            CHECK(src && mid && narrow && back);
            if (!src || !mid || !narrow || !back) return;
            std::memset(src, 0x5A, (size_t)(sp * h));
            for (int64_t r = 0; r < h; ++r)
                std::memcpy(src + r * sp, v.data() + r * n, (size_t)(n * 4));
            CHECK_OK(rad_memset_async(mid, 0xCC, np * h, st.s));
            CHECK_OK(rad_memset_async(back, 0xCC, sp * h, st.s));
            CHECK_OK(rad_memcpy_2d_cvt_async(mid, np, dt, src, sp, RAD_F32, n, h, st.s));
            CHECK_OK(rad_memcpy_async(narrow, mid, np * h, st.s));
            CHECK_OK(rad_memcpy_2d_cvt_async(back, sp, RAD_F32, mid, np, dt, n, h, st.s));
            CHECK_OK(rad_stream_sync(st.s));
            int64_t bad_n = 0, bad_w = 0, pad = 0;
            for (int64_t r = 0; r < h; ++r) {
                const uint16_t* q = (const uint16_t*)(narrow + r * np);
                const uint32_t* w = (const uint32_t*)(back + r * sp);
                for (int64_t i = 0; i < n; ++i) {
                    const uint16_t e = want_narrow(v[(size_t)(r * n + i)], dt);
                    if (q[i] != e) {
                        if (bad_n++ < 4)
                            fprintf(stderr, "    %s: %08x stored as %04x, want %04x\n",
                                    rad_dtype_name((uint32_t)dt),
                                    __builtin_bit_cast(uint32_t, v[(size_t)(r * n + i)]),
                                    q[i], e);
                    }
                    if (w[i] != __builtin_bit_cast(uint32_t, want_widen(e, dt))) ++bad_w;
                }
                for (int64_t b = n * 2; b < np; ++b) pad += narrow[r * np + b] != 0xCC;
                for (int64_t b = n * 4; b < sp; ++b) pad += back[r * sp + b] != 0xCC;
            }
            CHECK_EQ(bad_n, 0ll);
            CHECK_EQ(bad_w, 0ll);
            CHECK_EQ(pad, 0ll);
        }
    }
}

/* What the converting copy refuses, and the one pair it hands to the plain copy. */
TEST(a_converting_copy_refuses_what_it_does_not_convert) {
    Stream st;
    DevBuf<uint8_t> a(4096, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> b(4096, RAD_MEM_HOST_PINNED);
    CHECK(a && b);
    if (!a || !b) return;
    fill(a, 4096, 0xF00D);
    std::memset(b, 0, 4096);
    /* Equal dtypes: a pitched copy of the bytes, 64 elements of each 512-byte row. */
    CHECK_OK(rad_memcpy_2d_cvt_async(b, 512, RAD_F32, a, 512, RAD_F32, 64, 4, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    int64_t rows_wrong = 0, pad_wrong = 0;
    for (int64_t r = 0; r < 4; ++r) {
        rows_wrong += std::memcmp(a + r * 512, b + r * 512, 256) != 0;
        for (int64_t c = 256; c < 512; ++c) pad_wrong += b[r * 512 + c] != 0;
    }
    CHECK_EQ(rows_wrong, 0ll);
    CHECK_EQ(pad_wrong, 0ll);
    /* No conversion between the two 16-bit forms, nor from an integer. */
    CHECK_EQ(rad_memcpy_2d_cvt_async(b, 512, RAD_F16, a, 512, RAD_BF16, 64, 4, st.s),
             RAD_E_UNSUPPORTED);
    CHECK_EQ(rad_memcpy_2d_cvt_async(b, 512, RAD_BF16, a, 512, RAD_I32, 64, 4, st.s),
             RAD_E_UNSUPPORTED);
    /* A pitch shorter than its side's row. */
    CHECK_EQ(rad_memcpy_2d_cvt_async(b, 127, RAD_BF16, a, 512, RAD_F32, 64, 4, st.s),
             RAD_E_INVAL);
    CHECK_EQ(rad_memcpy_2d_cvt_async(b, 512, RAD_BF16, a, 255, RAD_F32, 64, 4, st.s),
             RAD_E_INVAL);
    CHECK_OK(rad_stream_sync(st.s));
}

/* Three laps of the kernel argument ring with no host wait. A backend that keeps kernel arguments
 * in host-rewritten memory must make each slot's new contents visible to its kernel; a stale slot
 * silently reruns the previous lap's arguments. Each copy moves a distinct 64-byte piece, so a
 * stale argument misplaces a piece and the comparison finds it. */
TEST(twelve_thousand_copies_each_land_where_their_own_arguments_say) {
    const int64_t piece = 64, n = 12000, bytes = piece * n;
    Stream st;
    DevBuf<uint8_t> host(bytes, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> back(bytes, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> src(bytes, RAD_MEM_DEVICE);
    DevBuf<uint8_t> dst(bytes, RAD_MEM_DEVICE);
    REQUIRE(host && back && src && dst);

    fill(host, bytes, 0xA11CE);
    CHECK_OK(rad_memcpy_async(src, host, bytes, st.s));
    /* Piece i of dst comes from piece (i * 7919) mod n of src, a permutation since 7919 is prime
     * and does not divide n, so no two copies share arguments. */
    for (int64_t i = 0; i < n; ++i)
        CHECK_OK(rad_memcpy_async(dst + i * piece, src + ((i * 7919) % n) * piece, piece, st.s));
    CHECK_OK(rad_memcpy_async(back, dst, bytes, st.s));
    CHECK_OK(rad_stream_sync(st.s));

    int64_t wrong = 0, first = -1;
    for (int64_t i = 0; i < n; ++i)
        if (std::memcmp(back + i * piece, host + ((i * 7919) % n) * piece, (size_t)piece) != 0) {
            if (first < 0) first = i;
            ++wrong;
        }
    CHECK_EQ(wrong, (int64_t)0);
    if (wrong) std::fprintf(stderr, "    first misplaced piece: %lld\n", (long long)first);
}

/* ------------------------------------------------------------------ ordering */

TEST(event_on_one_stream_orders_work_on_another) {
    const int64_t n = 4 << 20;
    const int     chain = 8;    /* copies stream A does before it records */
    const int     rounds = 3;   /* the race, run more than once */

    Stream a, b;
    CHECK(a.s && b.s);

    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> mid(n, RAD_MEM_DEVICE);
    DevBuf<uint8_t> dst(n, RAD_MEM_HOST);
    REQUIRE(src && mid && dst);

    for (int round = 0; round < rounds; ++round) {
        Event e_a, e_b;
        CHECK(e_a.e && e_b.e);

        fill(src, n, 0x51ED0000u + (uint32_t)round);

        /* Poison the intermediate from a synchronised point, so a read that jumps the queue sees
         * 0xEE rather than a stale copy of the right answer. */
        CHECK_OK(rad_memset_async(mid, 0xEE, n, b.s));
        CHECK_OK(rad_stream_sync(b.s));

        /* Enough work on A that an unordered reader on B lands in the middle of it. */
        CHECK_OK(rad_memset_async(mid, 0x00, n, a.s));
        for (int i = 0; i < chain; ++i) CHECK_OK(rad_memcpy_async(mid, src, n, a.s));
        CHECK_OK(rad_event_record(e_a.e, a.s));

        /* B waits on the event, not the host (no rad_stream_sync(a)): spec §5.4 requires
         * transfers without host synchronisation. */
        CHECK_OK(rad_event_wait(b.s, e_a.e));
        CHECK_OK(rad_memcpy_async(dst, mid, n, b.s));
        CHECK_OK(rad_event_record(e_b.e, b.s));

        CHECK_OK(rad_stream_sync(b.s));
        CHECK_EQ(std::memcmp(dst, src, (size_t)n), 0);

        /* Each timestamp is taken when its stream reaches the record, so B's precedes A's only if
         * the wait did nothing. */
        float ms = -1.0f;
        CHECK_OK(rad_event_elapsed_ms(e_a.e, e_b.e, &ms));
        CHECK(ms >= 0.0f);

        CHECK_OK(rad_stream_sync(a.s));
        CHECK_EQ(rad_event_query(e_a.e), 1);
        CHECK_EQ(rad_event_query(e_b.e), 1);
    }
}

/* Two streams joining each other hundreds of times, the host far ahead and one stream lagging, as
 * a model's two compute lanes meet every layer. A backend that reuses an event's completion object
 * before a wait on its previous record is reached turns that wait into one on a later record,
 * behind a join the lagging stream has not reached: a deadlock (this test would hang). The bytes
 * are checked too, since the joins also order the copies. */
TEST(two_streams_joining_each_other_hundreds_of_times_neither_deadlock_nor_reorder) {
    const int64_t big = 1 << 20, small = 4096;
    const int     joins = 400;
    Stream a, b;
    Event ea, eb;
    DevBuf<uint8_t> d0(big, RAD_MEM_DEVICE);
    DevBuf<uint8_t> d1(big, RAD_MEM_DEVICE);
    DevBuf<uint8_t> h(big, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> r(small, RAD_MEM_HOST_PINNED);
    REQUIRE(d0 && d1 && h && r);
    fill(h, big, 0x5EED);
    CHECK_OK(rad_memcpy_async(d0, h, big, a.s));
    for (int i = 0; i < joins; ++i) {
        /* b lags: 1 MiB per round against a's 4 KiB. */
        CHECK_OK(rad_event_record(ea.e, a.s));
        CHECK_OK(rad_event_wait(b.s, ea.e));
        CHECK_OK(rad_memcpy_async(d1, d0, big, b.s));
        CHECK_OK(rad_event_record(eb.e, b.s));
        CHECK_OK(rad_event_wait(a.s, eb.e));
        CHECK_OK(rad_memcpy_async(d0, d1, small, a.s));
    }
    CHECK_OK(rad_memcpy_async(r, d0, small, a.s));
    CHECK_OK(rad_stream_sync(a.s));
    CHECK_OK(rad_stream_sync(b.s));
    CHECK_EQ(std::memcmp(r, h, (size_t)small), 0);
}

TEST(an_event_destroyed_while_queued_work_names_it_still_orders_that_work) {
    /* Teardown (the mover's included) may destroy events whose record or wait has not run yet,
     * as HIP allows. Queued work must behave as if the handle were alive: the wait waits, the copy
     * behind it sees the bytes, and neither stream wedges. Events are churned between rounds so
     * memory freed too early is reused and overwritten. */
    const int64_t n = 4 << 20;
    Stream a, b;
    CHECK(a.s && b.s);
    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> mid(n, RAD_MEM_DEVICE);
    DevBuf<uint8_t> dst(n, RAD_MEM_HOST);
    REQUIRE(src && mid && dst);

    for (int round = 0; round < 4; ++round) {
        fill(src, n, 0xDE570000u + (uint32_t)round);
        CHECK_OK(rad_memset_async(mid, 0xEE, n, b.s));
        CHECK_OK(rad_stream_sync(b.s));

        RadEvent ga = nullptr, eb = nullptr;
        CHECK_OK(rad_event_create(&ga));
        CHECK_OK(rad_event_create(&eb));
        for (int i = 0; i < 8; ++i) CHECK_OK(rad_memcpy_async(mid, src, n, a.s));
        CHECK_OK(rad_event_record(ga, a.s));
        CHECK_OK(rad_event_wait(b.s, ga));
        CHECK_OK(rad_memcpy_async(dst, mid, n, b.s));
        CHECK_OK(rad_event_record(eb, b.s));
        rad_event_destroy(eb);
        rad_event_destroy(ga);
        for (int k = 0; k < 4; ++k) {
            Event churn;
            CHECK_OK(rad_event_record(churn.e, b.s));
        }

        CHECK_OK(rad_stream_sync(b.s));
        CHECK_OK(rad_stream_sync(a.s));
        CHECK_EQ(std::memcmp(dst, src, (size_t)n), 0);
    }
}

TEST(waiting_on_an_unrecorded_event_is_a_no_op) {
    /* The mover relies on this: a weight with no transfer in flight has an unrecorded event, and
     * an error here would force a branch on the issue path. */
    Stream st;
    Event e;
    CHECK_EQ(rad_event_query(e.e), 1);
    CHECK_OK(rad_event_wait(st.s, e.e));
    CHECK_OK(rad_stream_sync(st.s));
}

/* An advance runs at its place in stream order. The sampled token it accepts is the last thing a
 * step copies into place, and the advance is issued behind that copy without a host wait. On the
 * host backend each stream is a queue with a worker thread, so an advance run on the issuing
 * thread would read the previous token. A long chain of copies precedes the token's, so an advance
 * that jumps the queue reads the poison. */
TEST(an_advance_reads_the_token_a_copy_issued_before_it_delivers) {
    const int64_t big = 4 << 20;
    const int     chain = 16;
    Stream q;
    const RadStream s = q.s;
    REQUIRE(s != nullptr);
    DevBuf<uint8_t> blob_src(big, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> blob_dst(big, RAD_MEM_DEVICE);
    DevBuf<char> slab(4096, RAD_MEM_DEVICE);
    DevBuf<int32_t> src(64, RAD_MEM_DEVICE);
    DevBuf<rad::StepSlot> st((int64_t)sizeof(rad::StepSlot), RAD_MEM_DEVICE);
    DevBuf<int32_t> stage(4096, RAD_MEM_HOST_PINNED);
    REQUIRE(blob_src && blob_dst && slab && src && st && stage);
    std::memset(blob_src, 0x5A, (size_t)big);

    /* One device row that sampled row 0 with no drafts, at context 10, slot 0. */
    rad::AdvanceArgs a;
    a.mode = rad::ADV_ACCEPT;
    a.n_seq = 1;
    a.slab = slab;
    a.row_off = 0;   a.row_pitch = 1;
    a.tok_off = 16;  a.pos_off = 24; a.ctx_off = 32; a.acc_off = 40; a.out_off = 48;
    a.sid_off = 56;  a.cu_off = 64;  a.q_off = 72;   a.grp_off = 80;
    a.st = st;
    a.src = src;
    const int32_t layout[20] = { 1, 0, 0, 0,  0, 0,  0, 0,  10, 0,  0, 0,  0, 0,  0, 0,  0, 0,  1, 0 };
    std::memcpy(stage, layout, sizeof(layout));
    for (int round = 0; round < 3; ++round) {
        stage[64] = 7;                       /* the poison: what src holds before the copy */
        stage[65] = 4242 + round;            /* the token the copy delivers */
        REQUIRE(rad_memcpy_async(slab, stage, sizeof(layout), s) >= 0);
        REQUIRE(rad_memcpy_async(src, stage + 64, 4, s) >= 0);
        REQUIRE(rad_memset_async(st, 0, (int64_t)sizeof(rad::StepSlot), s) >= 0);
        REQUIRE(rad_stream_sync(s) >= 0);

        for (int i = 0; i < chain; ++i) REQUIRE(rad_memcpy_async(blob_dst, blob_src, big, s) >= 0);
        REQUIRE(rad_memcpy_async(src, stage + 65, 4, s) >= 0);
        CHECK_OK(rad::step_advance(a, s));
        rad::StepSlot got{};
        REQUIRE(rad_memcpy_async(stage + 128, st, (int64_t)sizeof(rad::StepSlot), s) >= 0);
        REQUIRE(rad_stream_sync(s) >= 0);
        std::memcpy(&got, stage + 128, sizeof(rad::StepSlot));
        CHECK_EQ(got.tok[0], 4242 + round);
        CHECK_EQ(got.ctx, 11);
        CHECK_EQ(got.n_acc, 1);
    }
}

TEST(the_null_stream_is_refused) {
    /* HIP's stream 0 serialises against every other blocking stream in the process, defeating
     * async transfers. Both backends refuse it, so the host backend cannot hide its use. */
    uint8_t a[16] = {}, b[16] = {};
    CHECK(rad_memcpy_async(a, b, sizeof a, nullptr) < 0);
    CHECK(std::strlen(rad_dev_last_error()) > 0);
    /* Drained by reading, per the header. */
    CHECK_EQ(std::strlen(rad_dev_last_error()), 0u);

    CHECK(rad_memset_async(a, 0, sizeof a, nullptr) < 0);
    CHECK(rad_stream_sync(nullptr) < 0);
}

/* ------------------------------------------------------------------ the file tier */

TEST(directfile_write_then_read_roundtrip) {
    const std::string path = temp_path("dio");
    const int64_t A = DirectFile::alignment();
    const int64_t body = 3 * A, tail = 123;

    DirectFile f;
    CHECK_OK(f.open(path.c_str(), RAD_DIO_READ | RAD_DIO_WRITE | RAD_DIO_CREATE | RAD_DIO_TRUNC |
                                  RAD_DIO_ALLOW_BUFFERED));
    if (!f.is_open()) return;
    if (!f.direct())
        fprintf(stderr, "       (note: %s has no O_DIRECT; the buffered fallback is under test)\n",
                path.c_str());
    CHECK_EQ(f.size(), (int64_t)0);

    /* The mover reads into pinned buffers, so the aligned path is tested with one: page-aligned
     * address, offset and length give one pread with no intermediate copy. */
    DevBuf<uint8_t> w(body, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> r(body, RAD_MEM_HOST_PINNED);
    CHECK(w && r);
    if (!w || !r) { f.close(); ::unlink(path.c_str()); return; }
    fill(w, body, 0xD1EC7);

    CHECK_OK(f.write_at(w, 0, body));
    CHECK_EQ(f.size(), body);

    /* The misaligned tail: an unaligned length from an unaligned stack buffer. This is the read
     * path's only bounce, needed because O_DIRECT returns EINVAL otherwise. */
    uint8_t t[tail];
    fill(t, tail, 0x7A11);
    CHECK_OK(f.write_at(t, body, tail));
    CHECK_EQ(f.size(), body + tail);

    std::memset(r, 0, (size_t)body);
    CHECK_OK(f.read_at(r, 0, body));
    CHECK_EQ(std::memcmp(r, w, (size_t)body), 0);

    uint8_t t2[tail];
    std::memset(t2, 0, sizeof t2);
    CHECK_OK(f.read_at(t2, body, tail));
    CHECK_EQ(std::memcmp(t2, t, sizeof t2), 0);

    /* A slice that is aligned at neither end and straddles two blocks. */
    uint8_t slice[2000];
    CHECK_OK(f.read_at(slice, 1000, sizeof slice));
    CHECK_EQ(std::memcmp(slice, w + 1000, sizeof slice), 0);

    /* One byte past the end is RAD_E_IO, not a short read: read_at fills exactly what was asked
     * or fails, so callers on the step path need not check a byte count. */
    CHECK(f.read_at(t2, body, tail + 1) < 0);
    CHECK(f.read_at(r, body + tail + A, A) < 0);

    /* An extent rounded out to the alignment past end of file (the container's last weight):
     * succeeds when what was needed arrived, fails when the needed bytes run past the end. */
    {
        DevBuf<uint8_t> big(body + A, RAD_MEM_HOST_PINNED);
        CHECK(big);
        if (big) {
            std::memset(big, 0, (size_t)(body + A));
            CHECK_OK(f.read_covering(big, 0, body + A, body + tail));
            CHECK_EQ(std::memcmp(big, w, (size_t)body), 0);
            CHECK_EQ(std::memcmp(big + body, t, (size_t)tail), 0);
            CHECK(f.read_covering(big, 0, body + A, body + tail + 1) < 0);
            CHECK(f.read_covering(big, A, body, body) < 0);          /* needed past the end */
            CHECK_OK(f.read_covering(big, A, body, body - A + tail));
            CHECK(f.read_covering(big, 0, A, A + 1) < 0);            /* need > bytes: refused */
        }
    }

    /* Reopen without O_TRUNC: the bytes are on disk, not in this handle. */
    f.close();
    CHECK_OK(f.open(path.c_str(), RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED));
    CHECK_EQ(f.size(), body + tail);
    std::memset(r, 0, (size_t)body);
    CHECK_OK(f.read_at(r, 0, body));
    CHECK_EQ(std::memcmp(r, w, (size_t)body), 0);
    f.close();

    CHECK(f.read_at(r, 0, A) < 0);          /* closed: RAD_E_STATE, not a crash */
    CHECK_EQ(f.size(), (int64_t)-1);
    ::unlink(path.c_str());
}

TEST(directfile_refuses_a_missing_file) {
    DirectFile f;
    CHECK(f.open("/nonexistent/rad/dio/path.bin", RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED) < 0);
    CHECK(!f.is_open());
    CHECK(f.open(nullptr, RAD_DIO_READ) < 0);
}

/* ------------------------------------------------------------------ elastic memory
 *
 * Elastic pools let two pools trade VRAM (the KV cache returns what no session holds and the
 * expert slab takes it). The trade is safe only if an address never moves, a granule still in use
 * is never unmapped, and a range reported as committed is actually backed. Each fails silently:
 * a kernel reads another group's blocks, or a fault hits a previously valid address, or the first
 * write past the old boundary faults under load.
 *
 * The risk is all interval arithmetic, so it is tested on the host backend, where a decommitted
 * page can also be shown gone by reading it back as zero.
 */

TEST(elastic_memory_takes_address_space_and_no_pages) {
    if (!need_vmem()) return;
    const int64_t g = rad::VMem::granularity();
    CHECK(g > 0);
    CHECK_EQ(g % 4096, 0);              /* a granule is whole pages */

    rad::VMem v;
    CHECK_OK(v.reserve(8 * g));
    CHECK(v.base() != nullptr);
    CHECK_EQ(v.size(), 8 * g);
    CHECK_EQ(v.committed(), 0);         /* reserved is not allocated */
    CHECK_EQ((int64_t)((uintptr_t)v.base() % (uintptr_t)g), 0);

    /* A size that is not a whole number of granules rounds up; otherwise the trailing partial
     * granule could never be committed. */
    rad::VMem odd;
    CHECK_OK(odd.reserve(g + 1));
    CHECK_EQ(odd.size(), 2 * g);

    CHECK_EQ(v.reserve(0), RAD_E_INVAL);
    CHECK_EQ(v.size(), 0);              /* a refused reserve releases what it held */
}

TEST(a_committed_range_is_backed_and_keeps_its_address) {
    if (!need_vmem(/*host_visible=*/true)) return;
    const int64_t g = rad::VMem::granularity();
    rad::VMem v;
    CHECK_OK(v.reserve(8 * g));
    void* const addr = v.base();

    CHECK_OK(v.commit(0, 2 * g));
    CHECK_EQ(v.committed(), 2 * g);
    CHECK(v.is_committed(0, 2 * g));
    CHECK(!v.is_committed(0, 3 * g));

    fill((uint8_t*)v.base(), 2 * g, 0x5eedu);
    uint8_t expect[128];
    fill(expect, sizeof expect, 0x5eedu);
    CHECK_EQ(std::memcmp(v.base(), expect, sizeof expect), 0);

    /* Growing at the far end keeps existing data and the base, from which every block index the
     * pool handed out is an offset. */
    CHECK_OK(v.commit(6 * g, 2 * g));
    CHECK_EQ(v.committed(), 4 * g);
    CHECK_EQ(v.base(), addr);
    CHECK_EQ(std::memcmp(v.base(), expect, sizeof expect), 0);
}

TEST(commit_rounds_outward_and_decommit_rounds_inward) {
    if (!need_vmem()) return;
    const int64_t g = rad::VMem::granularity();
    rad::VMem v;
    CHECK_OK(v.reserve(4 * g));

    /* Committing one byte commits its whole granule. */
    CHECK_OK(v.commit(g / 2, 1));
    CHECK_EQ(v.committed(), g);
    CHECK(v.is_committed(0, g));

    /* A decommit releases only whole granules; the rest of a partly covered granule is still
     * owned. */
    CHECK_OK(v.decommit(g / 2, 1));
    CHECK_EQ(v.committed(), g);
    CHECK_OK(v.decommit(0, g - 1));
    CHECK_EQ(v.committed(), g);
    CHECK_OK(v.decommit(0, g));
    CHECK_EQ(v.committed(), 0);
}

TEST(the_commit_quantum_is_the_pool_alignment_on_every_backend) {
    if (!need_vmem()) return;
    /* Both backends use RAD_ALIGN_POOL (which every pool is aligned to) as the granule, not the
     * driver's minimum (one reports a single host page), so the commit arithmetic checked without
     * a card is what a card performs, and growth avoids a driver call per page. */
    const int64_t g = rad::VMem::granularity();
    CHECK(g >= (int64_t)RAD_ALIGN_POOL);
    CHECK_EQ(g % (int64_t)RAD_ALIGN_POOL, 0);
}

TEST(committing_over_a_commit_maps_only_the_gap) {
    if (!need_vmem()) return;
    const int64_t g = rad::VMem::granularity();
    rad::VMem v;
    CHECK_OK(v.reserve(8 * g));

    /* A growing pool commits [0,n) each time n changes. The driver refuses overlapping maps, so
     * commit must map only the gap; a pool growing twice depends on it. */
    CHECK_OK(v.commit(0, 2 * g));
    CHECK_OK(v.commit(0, 5 * g));
    CHECK_EQ(v.committed(), 5 * g);
    CHECK_OK(v.commit(0, 5 * g));
    CHECK_EQ(v.committed(), 5 * g);

    /* Two islands and then the bridge between them. */
    rad::VMem w;
    CHECK_OK(w.reserve(8 * g));
    CHECK_OK(w.commit(0, g));
    CHECK_OK(w.commit(4 * g, g));
    CHECK_EQ(w.committed(), 2 * g);
    CHECK_OK(w.commit(0, 5 * g));
    CHECK_EQ(w.committed(), 5 * g);
    CHECK(w.is_committed(0, 5 * g));

    /* Past the end clamps rather than failing: the reserved range is the maximum. */
    CHECK_OK(w.commit(7 * g, 4 * g));
    CHECK_EQ(w.committed(), 6 * g);
}

TEST(decommitting_the_middle_leaves_the_ends) {
    if (!need_vmem()) return;
    const int64_t g = rad::VMem::granularity();
    rad::VMem v;
    CHECK_OK(v.reserve(8 * g));
    CHECK_OK(v.commit(0, 4 * g));
    CHECK_OK(v.decommit(g, g));

    CHECK_EQ(v.committed(), 3 * g);
    CHECK(v.is_committed(0, g));
    CHECK(!v.is_committed(g, g));
    CHECK(v.is_committed(2 * g, 2 * g));
    /* A span across the hole is not committed, which is what a caller checks before handing a
     * range to a kernel. */
    CHECK(!v.is_committed(0, 4 * g));

    /* Refilling the hole merges the extents, so the extent list does not grow without bound. */
    CHECK_OK(v.commit(g, g));
    CHECK_EQ(v.committed(), 4 * g);
    CHECK(v.is_committed(0, 4 * g));
}

TEST(a_recommitted_range_comes_back_zeroed) {
    if (!need_vmem(/*host_visible=*/true)) return;
    const int64_t g = rad::VMem::granularity();
    rad::VMem v;
    CHECK_OK(v.reserve(4 * g));
    CHECK_OK(v.commit(0, 2 * g));

    fill((uint8_t*)v.base(), 2 * g, 0xabcdu);
    CHECK((( uint8_t*)v.base())[g] != 0);

    /* Decommitted pages are actually released: recommitting returns zeroes, not the old bytes. A
     * decommit that only forgot the range would pass every test above. */
    CHECK_OK(v.decommit(0, 2 * g));
    CHECK_EQ(v.committed(), 0);
    CHECK_OK(v.commit(0, 2 * g));
    const uint8_t* b = (const uint8_t*)v.base();
    for (int64_t i = 0; i < 2 * g; i += 4093) CHECK_EQ((int)b[i], 0);
}

TEST(elastic_memory_is_accounted_and_released_whole) {
    if (!need_vmem()) return;
    const int64_t g = rad::VMem::granularity();
    const int64_t before = rad::rad_dev_vmem_committed();
    {
        rad::VMem v;
        CHECK_OK(v.reserve(8 * g));
        CHECK_OK(v.commit(0, 3 * g));
        CHECK_EQ(rad::rad_dev_vmem_committed() - before, 3 * g);
        CHECK_OK(v.decommit(0, g));
        CHECK_EQ(rad::rad_dev_vmem_committed() - before, 2 * g);
        /* Destruction releases what is still committed. Freeing a range with pages in it leaks
         * them and on some drivers fails the address free, so release() fixes the order. */
    }
    CHECK_EQ(rad::rad_dev_vmem_committed(), before);
}

/* ------------------------------------------------------------------ the ranged copy */

/* Every step's staging upload and the block-table entries that changed go through one ranged copy
 * per rank, so a wrong range offset is a wrong block id: another sequence's KV with fluent output.
 * The copy is issued behind a chain that rewrites the source, so it must read the chain's result,
 * and a range may overwrite part of the prefix after it is copied. The expected bytes are composed
 * on the host from the source's final contents. */
TEST(a_ranged_copy_lands_its_prefix_then_each_range_in_order) {
    const int64_t n = 8192, chain_bytes = 1 << 20;
    Stream st;
    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> next(n, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> big_a(chain_bytes, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> big_b(chain_bytes, RAD_MEM_DEVICE);
    DevBuf<RadCopyRange> list(8 * (int64_t)sizeof(RadCopyRange), RAD_MEM_HOST_PINNED);
    REQUIRE(src && dst && next && big_a && big_b && list);
    fill(src, n, 0x1234);
    fill(next, n, 0x5678);
    std::memset(big_a, 0x11, (size_t)chain_bytes);
    CHECK_OK(rad_memset_async(dst, 0xEE, n, st.s));
    CHECK_OK(rad_stream_sync(st.s));

    /* Five ranges: two adjacent at the destination, one written over the prefix, one from the
     * start of the source and one into the last bytes. */
    const RadCopyRange r[5] = {
        { 1024, 512, 64 }, { 2048, 576, 128 }, { 3000, 128, 32 }, { 0, 4000, 256 }, { 4, 8184, 8 },
    };
    std::memcpy(list, r, sizeof r);
    /* A chain ahead of the copy, ending with the source's final contents. */
    for (int i = 0; i < 8; ++i) CHECK_OK(rad_memcpy_async(big_b, big_a, chain_bytes, st.s));
    CHECK_OK(rad_memcpy_async(src, next, n, st.s));
    CHECK_OK(rad_memcpy_ranges_async(dst, src, 256, list, 5, st.s));
    CHECK_OK(rad_stream_sync(st.s));

    std::vector<uint8_t> want((size_t)n, 0xEE);
    std::memcpy(want.data(), next, 256);
    for (const RadCopyRange& x : r)
        std::memcpy(want.data() + x.dst, next + x.src, (size_t)x.bytes);
    CHECK_EQ(std::memcmp(dst, want.data(), (size_t)n), 0);

    /* Nothing to copy is not an error and moves nothing. */
    CHECK_OK(rad_memcpy_ranges_async(dst, src, 0, nullptr, 0, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(std::memcmp(dst, want.data(), (size_t)n), 0);
    CHECK_EQ(rad_memcpy_ranges_async(dst, src, 0, nullptr, 2, st.s), RAD_E_INVAL);
    CHECK_EQ(rad_memcpy_ranges_async(dst, src, -16, list, 1, st.s), RAD_E_INVAL);
}

/* The card's copy kernel moves 16-byte pieces: the prefix is a multiple of 16 and both bases are
 * 16-byte aligned. Both backends refuse a call outside that, so a caller bug fails on the host
 * suite and not first on a card. */
TEST(a_ranged_copy_refuses_what_the_cards_kernel_cannot_copy) {
    Stream st;
    DevBuf<uint8_t> src(4096, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(4096, RAD_MEM_HOST_PINNED);
    DevBuf<RadCopyRange> list((int64_t)sizeof(RadCopyRange), RAD_MEM_HOST_PINNED);
    REQUIRE(src && dst && list);
    *list.p = RadCopyRange{ 0, 0, 16 };
    CHECK_EQ(rad_memcpy_ranges_async(dst, src, 24, list, 1, st.s), RAD_E_INVAL);
    CHECK_EQ(rad_memcpy_ranges_async(dst + 4, src, 16, list, 1, st.s), RAD_E_UNSUPPORTED);
    CHECK_EQ(rad_memcpy_ranges_async(dst, src + 8, 16, list, 1, st.s), RAD_E_UNSUPPORTED);
    CHECK_OK(rad_memcpy_ranges_async(dst + 16, src + 32, 16, list, 1, st.s));
    CHECK_OK(rad_stream_sync(st.s));
}

/* ------------------------------------------------------------------ stream contract extras */

/* rad_stream_sync waits for the work submitted before the call, not for an empty queue: the step
 * thread syncs while another thread keeps issuing to the same stream, and a sync that waited for
 * the queue to drain would not return while the issuing continues. A pusher keeps the stream's
 * ring full: each pair is a 64 KiB copy and a copy of the pair's number into `last`. Every sync
 * must return while the pusher is still running, with every pair issued before it landed. */
TEST(stream_sync_returns_while_another_thread_keeps_issuing) {
    const int64_t piece = 64 << 10;
    const int64_t slots = 4096;          /* more pairs than the ring holds, so a slot is retired
                                          * before the pusher writes it again */
    Stream st;
    DevBuf<uint8_t> a(piece, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> b(piece, RAD_MEM_HOST_PINNED);
    DevBuf<uint32_t> seq(slots * 4, RAD_MEM_HOST_PINNED);
    DevBuf<uint32_t> last(64, RAD_MEM_HOST_PINNED);
    REQUIRE(a && b && seq && last);
    std::memset(a, 1, (size_t)piece);
    last[0] = 0;
    std::atomic<bool> stop{ false }, running{ true };
    std::atomic<int64_t> pushed{ 0 };
    std::thread pusher([&] {
        /* Bounded, so a sync that waits for an empty queue fails the checks below instead of
         * hanging: the pusher gives up after 100k pairs. */
        for (int64_t k = 1; !stop.load() && k <= 100000; ++k) {
            seq[k % slots] = (uint32_t)k;
            if (rad_memcpy_async(b, a, piece, st.s) < 0) break;
            if (rad_memcpy_async(last, seq + k % slots, 4, st.s) < 0) break;
            pushed.store(k);
        }
        running.store(false);
    });
    while (pushed.load() < 2048 && running.load()) std::this_thread::yield();
    int while_running = 0, behind = 0;
    for (int i = 0; i < 10; ++i) {
        const int64_t before = pushed.load();
        CHECK_OK(rad_stream_sync(st.s));
        while_running += running.load();
        behind += (int64_t)*(volatile uint32_t*)last.p < before;
    }
    stop.store(true);
    pusher.join();
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(while_running, 10);
    CHECK_EQ(behind, 0);
}

/* Only an event made for host waits can be waited on by the host; a local or plain event raises
 * no interrupt on a card, so a host sync on it is refused on both backends rather than spinning. */
TEST(a_host_sync_on_an_event_not_made_for_it_is_refused) {
    Stream st;
    RadEvent local = nullptr, plain = nullptr, host = nullptr;
    CHECK_OK(rad_event_create_local(&local));
    CHECK_OK(rad_event_create_as(&plain, 0));
    CHECK_OK(rad_event_create(&host));
    for (RadEvent e : { local, plain, host }) CHECK_OK(rad_event_record(e, st.s));
    CHECK_EQ(rad_event_sync(local), RAD_E_INVAL);
    CHECK_EQ(rad_event_sync(plain), RAD_E_INVAL);
    CHECK_OK(rad_event_sync(host));
    CHECK_OK(rad_stream_sync(st.s));
    /* Timing needs both events recorded. */
    RadEvent never = nullptr;
    CHECK_OK(rad_event_create(&never));
    float ms = 0;
    CHECK(rad_event_elapsed_ms(host, never, &ms) < 0);
    CHECK(rad_event_elapsed_ms(never, host, &ms) < 0);
    if (rad::device_is_host()) CHECK_EQ(rad_event_elapsed_ms(never, host, &ms), RAD_E_STATE);
    for (RadEvent e : { local, plain, host, never }) rad_event_destroy(e);
}

/* ------------------------------------------------------------------ gates */

/* Work queued behind a closed gate must not run until the host opens it, while work ahead of the
 * gate runs as usual: rad-kbench queues a whole timed batch behind one so the device never waits
 * for submission. The check behind the gate is bounded: a gate that does not hold would let a 2 KiB
 * copy land well inside 20 ms. */
TEST(nothing_behind_a_closed_gate_runs_until_it_opens) {
    Stream st;
    DevBuf<uint8_t> src(4096, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(4096, RAD_MEM_HOST_PINNED);
    REQUIRE(src && dst);
    fill(src, 4096, 7);
    std::memset(dst, 0, 4096);
    Event before, after;
    CHECK_OK(rad_memcpy_async(dst, src, 2048, st.s));
    CHECK_OK(rad_event_record(before.e, st.s));
    void* gate = nullptr;
    REQUIRE_EQ(rad_stream_gate(st.s, &gate), RAD_OK);
    REQUIRE(gate != nullptr);
    CHECK_OK(rad_memcpy_async(dst + 2048, src + 2048, 2048, st.s));
    CHECK_OK(rad_event_record(after.e, st.s));
    CHECK_OK(rad_event_sync(before.e));
    CHECK_EQ(std::memcmp(dst, src, 2048), 0);
    const auto t0 = std::chrono::steady_clock::now();
    int ran = 0;
    while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(20))
        ran |= rad_event_query(after.e) != 0;
    CHECK_EQ(ran, 0);
    int64_t untouched = 0;
    for (int i = 2048; i < 4096; ++i) untouched += ((volatile uint8_t*)dst.p)[i] == 0;
    CHECK_EQ(untouched, 2048ll);
    CHECK_OK(rad_gate_open(gate));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(rad_event_query(after.e), 1);
    CHECK_EQ(std::memcmp(dst, src, 4096), 0);
}

/* A ride a prefetch DMA list polls stays out of the signal pool until the engine has read it,
 * however early the caller returns it. The pool reuses a signal at 0 that no queue packet names,
 * and a DMA poll is none: a mark handed out again and set to 1 before the engine polls it would
 * hold the list until the next use completes, which can sit behind a wait for this very list. The
 * engine is held on an earlier list whose mark completes only once a gate opens, so the list
 * under test has not polled its mark when the mark's dispatch has run and it is returned. */
TEST(a_dma_lists_mark_stays_out_of_the_pool_until_the_engine_has_read_it) {
    if (rad::device_is_host()) SKIP("a card only");
    if (!rad_xp_supported(0)) SKIP("no prefetch DMA queue on this card");
    Stream held, st;
    DevBuf<uint8_t> a(256, RAD_MEM_DEVICE), b(256, RAD_MEM_DEVICE);
    DevBuf<uint32_t> word(64, RAD_MEM_HOST_PINNED);
    REQUIRE(a && b && word);
    *(volatile uint32_t*)word.p = 0;

    void* gate = nullptr;
    REQUIRE_EQ(rad_stream_gate(held.s, &gate), RAD_OK);
    void* first = nullptr;
    REQUIRE_EQ(rad_ride(held.s, &first), RAD_OK);
    CHECK_OK(rad_memset_async(a, 1, 256, held.s));
    REQUIRE_EQ(rad_xp_list(0, first, 0, nullptr, nullptr, nullptr, nullptr, 0, RAD_XP_NO_YIELD),
               RAD_OK);

    void* mark = nullptr;
    REQUIRE_EQ(rad_ride(st.s, &mark), RAD_OK);
    CHECK_OK(rad_memset_async(b, 2, 256, st.s));
    REQUIRE_EQ(rad_xp_list(0, mark, 0, nullptr, nullptr, nullptr, word, 7, RAD_XP_NO_YIELD),
               RAD_OK);
    CHECK_OK(rad_stream_sync(st.s));                 /* the mark is 0 now */
    rad_ride_release(mark, nullptr, 0);
    CHECK(!rad::aql::ride_reusable(mark));
    CHECK_EQ(*(volatile uint32_t*)word.p, 0u);

    CHECK_OK(rad_gate_open(gate));
    CHECK_OK(rad_stream_sync(held.s));
    const auto t0 = std::chrono::steady_clock::now();
    while (*(volatile uint32_t*)word.p != 7u &&
           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5))
        std::this_thread::yield();
    CHECK_EQ(*(volatile uint32_t*)word.p, 7u);
    bool back = false;
    while (!back && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(6))
        back = rad::aql::ride_reusable(mark);
    CHECK(back);
    rad_ride_release(first, nullptr, 0);
}

/* A DMA-completed event reads pending from rad_event_dma on, through the list's poll, until the
 * list has copied and written its 0. A caller that queries it between its adoption and the
 * stream-order arm (the mover's retire) must not see a copy that has not run. The stream is held
 * at a gate, so neither the arm's dispatch nor the list has run while the event is queried, and the
 * loop takes enough fresh signals for the pool to hand back used ones. */
TEST(a_dma_event_reads_pending_until_its_list_has_copied) {
    if (rad::device_is_host()) SKIP("a card only");
    if (!rad_xp_supported(0)) SKIP("no prefetch DMA queue on this card");
    constexpr int64_t kBytes = 64 << 10;
    Stream st, rd;
    DevBuf<uint8_t> src(kBytes, RAD_MEM_HOST_PINNED), dst(kBytes, RAD_MEM_DEVICE),
                    back(kBytes, RAD_MEM_HOST_PINNED), pad(256, RAD_MEM_DEVICE);
    REQUIRE(src && dst && back && pad);
    RadEvent ev = nullptr;
    REQUIRE_EQ(rad_event_create_as(&ev, RAD_EVENT_LOCAL | RAD_EVENT_ACQUIRE_SYSTEM), RAD_OK);
    for (int it = 0; it < 48; ++it) {
        for (int64_t i = 0; i < kBytes; ++i) src.p[i] = (uint8_t)(i * 7 + it * 13 + 1);
        CHECK_OK(rad_memset_async(dst, 0, kBytes, st.s));
        CHECK_OK(rad_stream_sync(st.s));

        void* gate = nullptr;
        REQUIRE_EQ(rad_stream_gate(st.s, &gate), RAD_OK);
        uint32_t* word = nullptr;
        REQUIRE_EQ(rad_event_dma(ev, st.s, &word), RAD_OK);
        CHECK_EQ(rad_event_query(ev), 0);
        void* mark = nullptr;
        REQUIRE_EQ(rad_ride(st.s, &mark), RAD_OK);
        CHECK_OK(rad_memset_async(pad, 1, 256, st.s));       /* the dispatch the ride completes on */
        const uint64_t s64 = (uint64_t)(uintptr_t)src.p, d64 = (uint64_t)(uintptr_t)dst.p,
                       n64 = (uint64_t)kBytes;
        REQUIRE_EQ(rad_xp_list(0, mark, 1, &s64, &d64, &n64, word, 0, RAD_XP_NO_YIELD), RAD_OK);
        rad_ride_release(mark, nullptr, 0);
        const auto t0 = std::chrono::steady_clock::now();
        int early = 0;
        while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2))
            early |= rad_event_query(ev) != 0;
        CHECK_EQ(early, 0);

        CHECK_OK(rad_gate_open(gate));
        bool done = false;
        while (!done && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5))
            done = rad_event_query(ev) == 1;
        CHECK(done);
        CHECK_OK(rad_event_wait(rd.s, ev));
        CHECK_OK(rad_memcpy_async(back, dst, kBytes, rd.s));
        CHECK_OK(rad_stream_sync(rd.s));
        CHECK_OK(rad_stream_sync(st.s));
        CHECK_EQ(std::memcmp(back.p, src.p, kBytes), 0);
    }
    rad_event_destroy(ev);
}

namespace {
/* The mover's DMA protocol for one copy on `st`: a system-scope release (an event without
 * RAD_EVENT_LOCAL), a fresh word, a ride on the next dispatch, the list, then a wait on the event
 * that acquires at system scope. */
void dma_copy_protocol(RadStream st, RadEvent wb, RadEvent ev, void* pad, const void* src, void* dst,
                       int64_t n) {
    CHECK_OK(rad_event_record(wb, st));
    uint32_t* word = nullptr;
    REQUIRE_EQ(rad_event_dma(ev, st, &word), RAD_OK);
    void* mark = nullptr;
    REQUIRE_EQ(rad_ride(st, &mark), RAD_OK);
    CHECK_OK(rad_memset_async(pad, 1, 256, st));
    const uint64_t s64 = (uint64_t)(uintptr_t)src, d64 = (uint64_t)(uintptr_t)dst, n64 = (uint64_t)n;
    REQUIRE_EQ(rad_xp_list(0, mark, 1, &s64, &d64, &n64, word, 0, RAD_XP_NO_YIELD | RAD_XP_NO_WAIT),
               RAD_OK);
    rad_ride_release(mark, nullptr, 0);
    CHECK_OK(rad_event_wait(st, ev));
}
}  // namespace

/* The DMA protocol is coherent with the L2 both ways, as memcpy_list_async_is_ordered_against_the_l2
 * _both_ways is for the generic list. Inbound: the destination's old bytes are in the L2 (a kernel
 * wrote and read them), the engine writes past it, and a kernel after the wait must read the new
 * bytes, and a dirty old line must not be written back over them later. Outbound: a kernel's
 * writes, still dirty in the L2, must reach the engine. */
TEST(the_dma_event_protocol_is_ordered_against_the_l2_both_ways) {
    if (rad::device_is_host()) SKIP("a card only");
    if (!rad_xp_supported(0)) SKIP("no prefetch DMA queue on this card");
    const int64_t n = 4 << 20;
    Stream st;
    DevBuf<uint8_t> src(n, RAD_MEM_HOST_PINNED), back(n, RAD_MEM_HOST_PINNED);
    /* Larger than the L2 and the infinity cache together, so streaming it evicts `a`. */
    const int64_t evict_n = 256ll << 20;
    DevBuf<uint8_t> a(n, RAD_MEM_DEVICE), b(n, RAD_MEM_DEVICE), pad(256, RAD_MEM_DEVICE),
                    evict(evict_n, RAD_MEM_DEVICE), want(n, RAD_MEM_HOST_PINNED);
    REQUIRE(src && back && a && b && pad && evict && want);
    RadEvent wb = nullptr, ev = nullptr;
    REQUIRE_EQ(rad_event_create_as(&wb, 0), RAD_OK);
    REQUIRE_EQ(rad_event_create_as(&ev, RAD_EVENT_LOCAL | RAD_EVENT_ACQUIRE_SYSTEM), RAD_OK);
    int stale = 0, lost = 0, overwritten = 0;
    for (int r = 0; r < 12; ++r) {
        fill(src, n, 0x2000u + (uint32_t)r);
        CHECK_OK(rad_memset_async(a, 0x40 + r, n, st.s));        /* dirty in the L2 */
        CHECK_OK(rad_memcpy_async(b, a, n, st.s));               /* a's lines read into the L2 */
        dma_copy_protocol(st.s, wb, ev, pad, src, a, n);
        CHECK_OK(rad_memcpy_async(b, a, n, st.s));               /* must read the list's bytes */
        CHECK_OK(rad_memcpy_async(back, b, n, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        stale += std::memcmp(back, src, (size_t)n) != 0;
        /* Evict what the L2 still holds of `a` by streaming another buffer through it, then read
         * `a` again: an old dirty line written back late would show here. */
        CHECK_OK(rad_memset_async(evict, 0x11, evict_n, st.s));
        CHECK_OK(rad_memcpy_async(back, a, n, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        overwritten += std::memcmp(back, src, (size_t)n) != 0;

        fill(want, n, 0x3000u + (uint32_t)r);
        CHECK_OK(rad_memcpy_async(b, want, n, st.s));
        CHECK_OK(rad_memcpy_async(a, b, n, st.s));               /* a kernel's writes, dirty in the L2 */
        std::memset(back, 0, (size_t)n);
        dma_copy_protocol(st.s, wb, ev, pad, a, back, n);
        CHECK_OK(rad_stream_sync(st.s));
        lost += std::memcmp(back, want, (size_t)n) != 0;
    }
    CHECK_EQ(stale, 0);
    CHECK_EQ(overwritten, 0);
    CHECK_EQ(lost, 0);
    rad_event_destroy(ev);
    rad_event_destroy(wb);
}

/* A word no list will complete (the copy went to the stream instead) is completed in stream order
 * by rad_event_dma_complete: the event reads done only after the stream got there, and the signal
 * goes back to the pool, so a run of such fallbacks does not grow it. A second completion of the
 * same word is refused rather than taking it below 0. */
TEST(an_abandoned_dma_word_completes_in_stream_order_and_returns_to_the_pool) {
    if (rad::device_is_host()) SKIP("a card only");
    if (!rad_xp_supported(0)) SKIP("no prefetch DMA queue on this card");
    Stream st;
    DevBuf<uint8_t> pad(256, RAD_MEM_DEVICE);
    REQUIRE(pad);
    RadEvent ev = nullptr;
    REQUIRE_EQ(rad_event_create_as(&ev, RAD_EVENT_LOCAL | RAD_EVENT_ACQUIRE_SYSTEM), RAD_OK);
    for (int it = 0; it < 64; ++it) {          /* warm the pool */
        uint32_t* word = nullptr;
        REQUIRE_EQ(rad_event_dma(ev, st.s, &word), RAD_OK);
        CHECK_OK(rad_event_dma_complete(ev, st.s));
    }
    CHECK_OK(rad_stream_sync(st.s));
    const int64_t made = rad::aql::signals_made();
    for (int it = 0; it < 2000; ++it) {
        void* gate = nullptr;
        const bool gated = it % 100 == 0;
        if (gated) REQUIRE_EQ(rad_stream_gate(st.s, &gate), RAD_OK);
        uint32_t* word = nullptr;
        REQUIRE_EQ(rad_event_dma(ev, st.s, &word), RAD_OK);
        CHECK_OK(rad_memset_async(pad, (int)(it & 0xff), 256, st.s));   /* the fallback copy */
        CHECK_OK(rad_event_dma_complete(ev, st.s));
        CHECK_EQ(rad_event_dma_complete(ev, st.s), RAD_E_STATE);
        if (gated) {
            CHECK_EQ(rad_event_query(ev), 0);
            CHECK_OK(rad_gate_open(gate));
            CHECK_OK(rad_stream_sync(st.s));
            CHECK_EQ(rad_event_query(ev), 1);
        }
    }
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ(rad_event_query(ev), 1);
    CHECK(rad::aql::signals_made() - made < 256);
    rad_event_destroy(ev);
}

/* RAD_XP_NO_WAIT refuses a list the ring has no room for, at once and with nothing written, instead
 * of waiting on the host. The engine is held on a first list's mark (a ride on a gated stream), so
 * lists of many small copies fill the ring behind it. Once the gate opens the ring drains, every
 * accepted list runs, and a list fits again. */
TEST(a_no_wait_dma_list_is_refused_when_the_ring_is_full) {
    if (rad::device_is_host()) SKIP("a card only");
    if (!rad_xp_supported(0)) SKIP("no prefetch DMA queue on this card");
    Stream held;
    constexpr int kRanges = 1024;   /* 7 dwords each: about 28 KiB of ring a list */
    DevBuf<uint8_t> a(kRanges * 64, RAD_MEM_DEVICE), b(kRanges * 64, RAD_MEM_DEVICE),
                    pad(256, RAD_MEM_DEVICE);
    DevBuf<uint32_t> word(64, RAD_MEM_HOST_PINNED);
    REQUIRE(a && b && pad && word);
    std::vector<uint64_t> src(kRanges), dst(kRanges), len(kRanges, 64);
    for (int i = 0; i < kRanges; ++i) {
        src[(size_t)i] = (uint64_t)(uintptr_t)(a.p + i * 64);
        dst[(size_t)i] = (uint64_t)(uintptr_t)(b.p + i * 64);
    }
    *(volatile uint32_t*)word.p = 0;
    void* gate = nullptr;
    REQUIRE_EQ(rad_stream_gate(held.s, &gate), RAD_OK);
    void* mark = nullptr;
    REQUIRE_EQ(rad_ride(held.s, &mark), RAD_OK);
    CHECK_OK(rad_memset_async(pad, 1, 256, held.s));
    REQUIRE_EQ(rad_xp_list(0, mark, 0, nullptr, nullptr, nullptr, nullptr, 0, RAD_XP_NO_YIELD), RAD_OK);
    rad_ride_release(mark, nullptr, 0);
    const int64_t behind0 = rad_xp_behind(0);
    int accepted = 0, rc = RAD_OK;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 200 && rc == RAD_OK; ++i) {
        rc = rad_xp_list(0, nullptr, kRanges, src.data(), dst.data(), len.data(), word, (uint32_t)(i + 1),
                         RAD_XP_NO_YIELD | RAD_XP_NO_WAIT);
        if (rc == RAD_OK) ++accepted;
    }
    const auto took = std::chrono::steady_clock::now() - t0;
    CHECK_EQ(rc, (int)RAD_E_FULL);
    CHECK(accepted > 0);
    CHECK(took < std::chrono::seconds(2));
    CHECK_EQ(rad_xp_behind(0) - behind0, (int64_t)accepted);   /* the refused list wrote nothing */
    CHECK_EQ(*(volatile uint32_t*)word.p, 0u);                    /* nothing has run */

    CHECK_OK(rad_gate_open(gate));
    CHECK_OK(rad_stream_sync(held.s));
    const auto t1 = std::chrono::steady_clock::now();
    while (rad_xp_behind(0) > 0 && std::chrono::steady_clock::now() - t1 < std::chrono::seconds(10))
        std::this_thread::yield();
    CHECK_EQ(rad_xp_behind(0), (int64_t)0);
    CHECK_EQ(*(volatile uint32_t*)word.p, (uint32_t)accepted);   /* the last accepted list's word */
    CHECK_EQ(rad_xp_list(0, nullptr, kRanges, src.data(), dst.data(), len.data(), nullptr, 0,
                         RAD_XP_NO_YIELD | RAD_XP_NO_WAIT), RAD_OK);
    const auto t2 = std::chrono::steady_clock::now();
    while (rad_xp_behind(0) > 0 && std::chrono::steady_clock::now() - t2 < std::chrono::seconds(10))
        std::this_thread::yield();
    CHECK_EQ(rad_xp_behind(0), (int64_t)0);   /* nothing outstanding when the buffers go */
}

/* A ride signal armed on a stream that is drained before any dispatch consumes it must be
 * completed and cleared by rad_stream_sync so waiters unblock and later rides succeed. */
TEST(ride_completes_on_stream_sync_without_dispatch) {
    if (!rad_xp_supported(0)) return;
    Stream s, waiter;
    void* tok1 = nullptr;
    REQUIRE_EQ(rad_ride(s.s, &tok1), RAD_OK);
    CHECK_OK(rad_stream_sync(s.s));
    CHECK_OK(rad_ride_wait(waiter.s, tok1));
    CHECK_OK(rad_stream_sync(waiter.s));
    void* tok2 = nullptr;
    REQUIRE_EQ(rad_ride(s.s, &tok2), RAD_OK);
    CHECK_OK(rad_stream_sync(s.s));
    rad_ride_release(tok2, nullptr, 0);
}

/* A host wait on a stream at a closed gate could only end when the waiting thread opened it, so it
 * is refused with RAD_E_STATE instead of hanging, and works again once the gate is open. */
TEST(a_host_wait_on_a_gated_stream_is_refused_not_a_deadlock) {
    Stream st;
    void* gate = nullptr;
    REQUIRE_EQ(rad_stream_gate(st.s, &gate), RAD_OK);
    CHECK_EQ(rad_stream_sync(st.s), RAD_E_STATE);
    CHECK(std::strstr(rad_dev_last_error(), "closed gate") != nullptr);
    CHECK_OK(rad_gate_open(gate));
    CHECK_OK(rad_stream_sync(st.s));
}

/* Behind a closed gate the queue only fills. Submissions up to the room succeed and the one after
 * is refused rather than waiting for room that cannot appear; opening the gate runs every accepted
 * submission in order. The ring holds 1024 tasks, the gate's own among them until the worker takes
 * it, so 1023 or 1024 fit. */
TEST(a_full_gated_queue_refuses_the_next_submission_instead_of_waiting) {
    if (!need_host_backend()) return;
    Stream st;
    DevBuf<uint8_t> a(64, RAD_MEM_DEVICE);
    REQUIRE(a);
    void* gate = nullptr;
    REQUIRE_EQ(rad_stream_gate(st.s, &gate), RAD_OK);
    CHECK(rad_gate_room(st.s) >= 1023);
    int ok = 0, refused = 0;
    for (int i = 0; i < 2048 && !refused; ++i) {
        const int rc = rad_memset_async(a, (ok + 1) & 0xff, 64, st.s);
        if (rc == RAD_OK) {
            ++ok;
        } else {
            CHECK_EQ(rc, RAD_E_STATE);
            ++refused;
        }
    }
    CHECK_EQ(refused, 1);
    CHECK(ok == 1023 || ok == 1024);
    CHECK_EQ(rad_gate_room(st.s), 0ll);
    CHECK_OK(rad_gate_open(gate));
    CHECK_OK(rad_stream_sync(st.s));
    CHECK_EQ((int)a[0], ok & 0xff);
    CHECK_EQ((int)a[63], ok & 0xff);
}

/* The point of a gate: two events around work queued behind it time the work, not the host. The
 * host stalls 20 ms between the two records; without a gate that stall is inside the interval,
 * with one it is not. Timing is the behaviour here, and the margins are an order of magnitude. */
TEST(events_behind_a_gate_leave_the_hosts_submission_time_out) {
    const bool prev_prof = rad::aql::profiling_enabled();
    rad::aql::set_profiling_enabled(true);
    struct ProfGuard {
        bool prev;
        ~ProfGuard() { rad::aql::set_profiling_enabled(prev); }
    } prof_guard{ prev_prof };
    Stream st;
    DevBuf<uint8_t> a(4096, RAD_MEM_DEVICE);
    REQUIRE(a);
    Event e0, e1;
    float open_ms = 0, gated_ms = 0;
    for (const bool gated : { false, true }) {
        void* gate = nullptr;
        if (gated) REQUIRE_EQ(rad_stream_gate(st.s, &gate), RAD_OK);
        CHECK_OK(rad_event_record(e0.e, st.s));
        CHECK_OK(rad_memset_async(a, 1, 4096, st.s));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK_OK(rad_memset_async(a, 2, 4096, st.s));
        CHECK_OK(rad_event_record(e1.e, st.s));
        if (gated) CHECK_OK(rad_gate_open(gate));
        CHECK_OK(rad_stream_sync(st.s));
        CHECK_OK(rad_event_elapsed_ms(e0.e, e1.e, gated ? &gated_ms : &open_ms));
    }
    CHECK(open_ms >= 15.0f);
    CHECK(gated_ms < 10.0f);
}

/* A pitched copy is ordered behind the copies before it like any other, and either pitch shorter
 * than the row is refused, not clamped. */
TEST(a_pitched_copy_reads_what_the_copies_before_it_wrote) {
    const int64_t W = 40, H = 9, SP = 64, DP = 48, big = 1 << 20;
    Stream st;
    DevBuf<uint8_t> src(SP * H, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> next(SP * H, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> dst(DP * H, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> big_a(big, RAD_MEM_HOST_PINNED);
    DevBuf<uint8_t> big_b(big, RAD_MEM_DEVICE);
    REQUIRE(src && next && dst && big_a && big_b);
    fill(src, SP * H, 1);
    fill(next, SP * H, 2);
    std::memset(big_a, 0, (size_t)big);
    CHECK_OK(rad_memset_async(dst, 0xCC, DP * H, st.s));
    for (int i = 0; i < 16; ++i) CHECK_OK(rad_memcpy_async(big_b, big_a, big, st.s));
    CHECK_OK(rad_memcpy_async(src, next, SP * H, st.s));
    CHECK_OK(rad_memcpy_2d_async(dst, DP, src, SP, W, H, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    int64_t wrong = 0;
    for (int64_t r = 0; r < H; ++r)
        for (int64_t c = 0; c < DP; ++c)
            wrong += dst[r * DP + c] != (c < W ? next[r * SP + c] : 0xCC);
    CHECK_EQ(wrong, 0ll);
    CHECK(rad_memcpy_2d_async(dst, DP, src, W - 1, W, H, st.s) < 0);
    CHECK(rad_memcpy_2d_async(dst, W - 1, src, SP, W, H, st.s) < 0);
    CHECK_OK(rad_memcpy_2d_async(dst, DP, src, SP, 0, H, st.s));     /* empty: nothing to do */
}

/* Freeing memory the device layer did not allocate would corrupt the heap; the host backend
 * refuses it with a warning and keeps its accounting. */
TEST(freeing_a_pointer_the_device_layer_did_not_allocate_is_ignored) {
    if (!need_host_backend()) return;
    int64_t used0 = 0, used1 = 0;
    CHECK_OK(rad::dev_vram_used(0, &used0));
    uint8_t on_stack[64];
    const std::string err = stderr_of([&] { rad_dev_free(on_stack, RAD_MEM_DEVICE); });
    CHECK(has(err, "not allocated by the device layer"));
    CHECK_OK(rad::dev_vram_used(0, &used1));
    CHECK_EQ(used1, used0);
}

/* ------------------------------------------------------------------ code objects */

/* The AQL backend picks the card's code object out of a kernel library's fat binary and reads
 * each kernel's argument layout from its metadata. This decides whether a library loads at all
 * on a given card, and a misread argument offset faults every launch. The readers are host code,
 * checked here against byte images built to the formats' specifications. */
namespace {

/* A clang offload bundle: magic, entry count, then per entry (offset, size, triple length,
 * triple), then the payloads. */
std::vector<unsigned char> offload_bundle(const std::vector<std::pair<std::string, std::string>>& e) {
    std::vector<unsigned char> b;
    auto u64 = [&b](uint64_t v) {
        for (int k = 0; k < 8; ++k) b.push_back((unsigned char)(v >> (8 * k)));
    };
    const char magic[] = "__CLANG_OFFLOAD_BUNDLE__";
    b.insert(b.end(), magic, magic + 24);
    u64(e.size());
    uint64_t off = 32;
    for (const auto& x : e) off += 24 + x.first.size();
    for (const auto& x : e) {
        u64(off);
        u64(x.second.size());
        u64(x.first.size());
        b.insert(b.end(), x.first.begin(), x.first.end());
        off += x.second.size();
    }
    for (const auto& x : e) b.insert(b.end(), x.second.begin(), x.second.end());
    return b;
}

/* The payload `bundle_code_object` picked, or "" when it refused. */
std::string pick(const std::vector<unsigned char>& b, const std::vector<std::string>& isas,
                 std::string* why = nullptr) {
    const void* out = nullptr;
    size_t size = 0;
    std::string w;
    const bool ok = rad::aql::bundle_code_object(b.data(), isas, &out, &size, &w);
    if (why) *why = w;
    if (!ok) return std::string();
    return std::string((const char*)out, size);
}

/* A minimal msgpack writer: the forms code object metadata uses. */
struct MsgPack {
    std::vector<unsigned char> b;
    void map(uint32_t n) { b.push_back((unsigned char)(0x80 | n)); }
    void arr(uint32_t n) { b.push_back((unsigned char)(0x90 | n)); }
    void str(const std::string& s) {
        if (s.size() < 32) b.push_back((unsigned char)(0xa0 | s.size()));
        else { b.push_back(0xd9); b.push_back((unsigned char)s.size()); }
        b.insert(b.end(), s.begin(), s.end());
    }
    void uint(uint64_t v) {
        if (v < 128) { b.push_back((unsigned char)v); return; }
        const int nb = v < 0x10000 ? 2 : v < 0x100000000ull ? 4 : 8;
        b.push_back(nb == 2 ? 0xcd : nb == 4 ? 0xce : 0xcf);
        for (int k = nb - 1; k >= 0; --k) b.push_back((unsigned char)(v >> (8 * k)));
    }
    void boolean(bool v) { b.push_back(v ? 0xc3 : 0xc2); }
};

/* An ELF64 file with one PT_NOTE program header whose note is NT_AMDGPU_METADATA over `desc`.
 * `cut` drops bytes from the end of the file. */
std::vector<unsigned char> elf_with_note(const std::vector<unsigned char>& desc, size_t cut = 0) {
    std::vector<unsigned char> f(64 + 56, 0);
    f[0] = 0x7f; f[1] = 'E'; f[2] = 'L'; f[3] = 'F'; f[4] = 2; f[5] = 1;
    auto put = [&f](size_t at, uint64_t v, int nb) {
        for (int k = 0; k < nb; ++k) f[at + (size_t)k] = (unsigned char)(v >> (8 * k));
    };
    put(32, 64, 8);                                  /* e_phoff */
    put(54, 56, 2);                                  /* e_phentsize */
    put(56, 1, 2);                                   /* e_phnum */
    const size_t note = f.size();
    std::vector<unsigned char> n(12, 0);
    const uint32_t namesz = 7, descsz = (uint32_t)desc.size(), type = 32;
    std::memcpy(n.data(), &namesz, 4);
    std::memcpy(n.data() + 4, &descsz, 4);
    std::memcpy(n.data() + 8, &type, 4);
    const char name[8] = "AMDGPU";
    n.insert(n.end(), name, name + 8);
    n.insert(n.end(), desc.begin(), desc.end());
    while (n.size() % 4) n.push_back(0);
    put(64, 4, 4);                                   /* p_type = PT_NOTE */
    put(64 + 8, note, 8);                            /* p_offset */
    put(64 + 32, n.size(), 8);                       /* p_filesz */
    f.insert(f.end(), n.begin(), n.end());
    f.resize(f.size() - cut);
    return f;
}

/* Metadata for two kernels: one with an explicit scalar, a buffer, a hidden block count and the
 * hostcall buffer this backend does not provide; one with no arguments and a long symbol. */
std::vector<unsigned char> two_kernels() {
    MsgPack m;
    m.map(2);
    m.str("amdhsa.version"); m.arr(2); m.uint(1); m.uint(2);
    m.str("amdhsa.kernels"); m.arr(2);
    m.map(6);
    m.str(".symbol"); m.str("scale.kd");
    m.str(".kernarg_segment_size"); m.uint(280);
    m.str(".group_segment_fixed_size"); m.uint(70000);
    m.str(".private_segment_fixed_size"); m.uint(16);
    m.str(".uses_dynamic_stack"); m.boolean(false);
    m.str(".args"); m.arr(4);
    const struct { uint32_t off, size; const char* kind; } args[4] = {
        { 0, 4, "by_value" }, { 8, 8, "global_buffer" }, { 16, 4, "hidden_block_count_x" },
        { 24, 8, "hidden_hostcall_buffer" },
    };
    for (const auto& a : args) {
        m.map(3);
        m.str(".offset"); m.uint(a.off);
        m.str(".size"); m.uint(a.size);
        m.str(".value_kind"); m.str(a.kind);
    }
    m.map(3);
    m.str(".symbol"); m.str("a_kernel_whose_symbol_is_longer_than_31.kd");
    m.str(".uses_dynamic_stack"); m.boolean(true);
    m.str(".kernarg_segment_size"); m.uint(0);
    return m.b;
}

}  /* namespace */

TEST(the_cards_exact_code_object_wins_and_its_family_build_is_the_fallback) {
    const auto b = offload_bundle({
        { "host-x86_64-unknown-linux-gnu-", "HOST" },
        { "hipv4-amdgcn-amd-amdhsa--gfx1201", "EXACT" },
        { "hipv4-amdgcn-amd-amdhsa--gfx12-generic", "FAMILY" },
        { "hipv4-amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-", "PINNED" },
        { "hipv4-amdgcn-amd-amdhsa--gfx942", "ANYMODE" },
        { "hipv4-amdgcn-amd-amdhsa--gfx1100", "" },          /* an empty entry is skipped */
    });
    const std::string pre = "amdgcn-amd-amdhsa--";
    CHECK_EQ(pick(b, { pre + "gfx1201", pre + "gfx12-generic" }), std::string("EXACT"));
    CHECK_EQ(pick(b, { pre + "gfx1200", pre + "gfx12-generic" }), std::string("FAMILY"));
    /* A code object pinned to the card's mode beats one that runs in either mode, and one pinned
     * to another mode never runs. */
    CHECK_EQ(pick(b, { pre + "gfx942:sramecc+:xnack-" }), std::string("PINNED"));
    CHECK_EQ(pick(b, { pre + "gfx942:sramecc-:xnack-" }), std::string("ANYMODE"));
    CHECK_EQ(pick(b, { "gfx942:sramecc+:xnack-" }), std::string("PINNED"));   /* no prefix */
    std::string why;
    CHECK_EQ(pick(b, { pre + "gfx1100" }, &why), std::string());
    CHECK(has(why, "gfx1201") && has(why, "gfx942:sramecc+:xnack-") && has(why, "this card runs [gfx1100]"));
    /* A card without the mode a code object pins cannot run it. */
    const auto pinned = offload_bundle({ { "hip-amdgcn-amd-amdhsa--gfx90a:xnack-", "X" } });
    CHECK_EQ(pick(pinned, { pre + "gfx90a" }, &why), std::string());
    CHECK_EQ(pick(pinned, { pre + "gfx90a:xnack-" }), std::string("X"));
}

TEST(a_bundle_that_is_not_one_is_refused_by_name) {
    const std::string pre = "amdgcn-amd-amdhsa--";
    std::string why;
    std::vector<unsigned char> ccob(64, 0);
    std::memcpy(ccob.data(), "CCOB", 4);
    CHECK_EQ(pick(ccob, { pre + "gfx1201" }, &why), std::string());
    CHECK(has(why, "compressed"));
    std::vector<unsigned char> junk(64, 'x');
    CHECK_EQ(pick(junk, { pre + "gfx1201" }, &why), std::string());
    CHECK(has(why, "does not start with"));
    auto none = offload_bundle({});
    CHECK_EQ(pick(none, { pre + "gfx1201" }, &why), std::string());
    CHECK(has(why, "entry count"));
    auto many = offload_bundle({ { "hip-amdgcn-amd-amdhsa--gfx1201", "A" } });
    const uint64_t n = 4097;
    std::memcpy(many.data() + 24, &n, 8);
    CHECK_EQ(pick(many, { pre + "gfx1201" }, &why), std::string());
    CHECK(has(why, "entry count"));
    auto triple = offload_bundle({ { "hip-amdgcn-amd-amdhsa--gfx1201", "A" } });
    const uint64_t tl = 5000;
    std::memcpy(triple.data() + 32 + 16, &tl, 8);
    CHECK_EQ(pick(triple, { pre + "gfx1201" }, &why), std::string());
    CHECK(has(why, "triple"));
    const void* out = (const void*)1;
    size_t size = 1;
    CHECK(!rad::aql::bundle_code_object(nullptr, { pre + "gfx1201" }, &out, &size, &why));
    CHECK(out == nullptr && size == 0);
}

TEST(kernel_argument_layouts_come_from_the_metadata_note) {
    const auto elf = elf_with_note(two_kernels());
    std::vector<rad::aql::KernelMeta> ks;
    std::string why;
    REQUIRE(rad::aql::code_object_kernels(elf.data(), elf.size(), &ks, &why));
    REQUIRE_EQ(ks.size(), 2u);
    const rad::aql::KernelMeta& k = ks[0];
    CHECK_EQ(k.symbol, std::string("scale.kd"));
    CHECK_EQ(k.kernarg_size, 280u);
    CHECK_EQ(k.group_size, 70000u);
    CHECK_EQ(k.private_size, 16u);
    CHECK(!k.dynamic_stack);
    REQUIRE_EQ(k.args.size(), 4u);
    using H = rad::aql::Hidden;
    const struct { uint32_t off, size; H h; } want[4] = {
        { 0, 4, H::None }, { 8, 8, H::None }, { 16, 4, H::BlockCountX }, { 24, 8, H::Unsupported },
    };
    for (size_t i = 0; i < 4; ++i) {
        CHECK_EQ(k.args[i].offset, want[i].off);
        CHECK_EQ(k.args[i].size, want[i].size);
        CHECK(k.args[i].hidden == want[i].h);
    }
    CHECK_EQ(k.args[3].kind, std::string("hidden_hostcall_buffer"));
    CHECK_EQ(ks[1].symbol, std::string("a_kernel_whose_symbol_is_longer_than_31.kd"));
    CHECK(ks[1].dynamic_stack);
    CHECK(ks[1].args.empty());
}

TEST(a_damaged_code_object_is_refused_not_misread) {
    std::vector<rad::aql::KernelMeta> ks;
    std::string why;
    /* The note's descriptor cut short: the metadata is not there. */
    auto cut = elf_with_note(two_kernels(), 40);
    CHECK(!rad::aql::code_object_kernels(cut.data(), cut.size(), &ks, &why));
    CHECK(has(why, "metadata"));
    /* The note intact but its msgpack truncated inside a map. */
    std::vector<unsigned char> half = two_kernels();
    half.resize(half.size() / 2);
    auto bad = elf_with_note(half);
    CHECK(!rad::aql::code_object_kernels(bad.data(), bad.size(), &ks, &why));
    CHECK(has(why, "malformed"));
    /* Not ELF64, and program headers past the end. */
    std::vector<unsigned char> elf = elf_with_note(two_kernels());
    elf[4] = 1;
    CHECK(!rad::aql::code_object_kernels(elf.data(), elf.size(), &ks, &why));
    CHECK(has(why, "64-bit ELF"));
    elf = elf_with_note(two_kernels());
    elf[56] = 200;
    CHECK(!rad::aql::code_object_kernels(elf.data(), elf.size(), &ks, &why));
    CHECK(has(why, "past its end"));
    /* Metadata without a kernel list. */
    MsgPack m;
    m.map(1);
    m.str("amdhsa.version"); m.arr(0);
    auto nolist = elf_with_note(m.b);
    CHECK(!rad::aql::code_object_kernels(nolist.data(), nolist.size(), &ks, &why));
    CHECK(has(why, "amdhsa.kernels"));
}

/* ------------------------------------------------------------------ parking (paging.cpp)
 *
 * An engine's large device allocations are mapped in chunks a park can take off the card and put
 * back at the same address. Whatever route a chunk's bytes take while it is out (a host copy, the
 * disk tier, a copy kept from an earlier park, the container it was loaded from), they must come
 * back exact.
 */
namespace {

/* The paging chunk (paging.cpp's kChunk). */
constexpr int64_t kParkChunk = (int64_t)64 << 20;

/* One pageable allocation under engine owner `owner`, and in `want` the pattern it should hold
 * (upload() writes it). The owner's scope stays current for the object's life, so further
 * allocations join the same owner. */
struct Paged {
    rad::EngineScope es;
    int owner;
    int64_t n;
    void* d = nullptr;
    std::vector<uint8_t> want;
    RadStream s = nullptr;
    Paged(int o, int64_t bytes, uint32_t seed)
        : es(o, "paging-test"), owner(o), n(bytes), want((size_t)bytes) {
        rad_dev_set(0);
        fill(want.data(), n, seed);
        d = rad_dev_alloc(n, RAD_MEM_DEVICE);
        rad_stream_create(&s, 0);
    }
    ~Paged() {
        if (d) rad_dev_free(d, RAD_MEM_DEVICE);
        if (s) rad_stream_destroy(s);
    }
    /* Through pinned memory: an async copy reads its host side when it runs. */
    int upload() {
        void* h = rad_dev_alloc(n, RAD_MEM_HOST_PINNED);
        if (!h) return RAD_E_NOMEM;
        std::memcpy(h, want.data(), (size_t)n);
        int rc = rad_memcpy_async(d, h, n, s);
        if (rc >= 0) rc = rad_stream_sync(s);
        rad_dev_free(h, RAD_MEM_HOST_PINNED);
        return rc;
    }
    /* Index of the first byte that differs from `want`, -1 when none does, -2 when the copy back
     * fails. */
    int64_t first_bad() {
        /* Compared in the pinned buffer itself: a copy of it would be another n bytes of first
         * touches, which is most of what these cases cost on a host whose page faults are slow. */
        void* h = rad_dev_alloc(n, RAD_MEM_HOST_PINNED);
        if (!h) return -2;
        if (rad_memcpy_async(h, d, n, s) < 0 || rad_stream_sync(s) < 0) {
            rad_dev_free(h, RAD_MEM_HOST_PINNED);
            return -2;
        }
        const uint8_t* got = static_cast<const uint8_t*>(h);
        int64_t first = -1, count = 0;
        for (int64_t i = 0; i < n; ++i)
            if (got[(size_t)i] != want[(size_t)i]) {
                if (first < 0) first = i;
                ++count;
            }
        if (first >= 0) {
            std::fprintf(stderr, "    %lld of %lld bytes differ, first at %lld (got %02x, want %02x); by chunk:",
                         (long long)count, (long long)n, (long long)first, got[(size_t)first],
                         want[(size_t)first]);
            for (int64_t c0 = 0; c0 < n; c0 += kParkChunk) {
                int64_t b = 0;
                for (int64_t i = c0; i < std::min(n, c0 + kParkChunk); ++i) b += got[(size_t)i] != want[(size_t)i];
                std::fprintf(stderr, " %lld", (long long)b);
            }
            std::fprintf(stderr, "\n");
        }
        rad_dev_free(h, RAD_MEM_HOST_PINNED);
        return first;
    }
};

/* A disk tier of the case's own, under the binary's temporary directory. */
std::string park_dir() {
    static int n = 0;
    const std::string d = radtest::tmpdir() + "/park-" + std::to_string(++n);
    return ::mkdir(d.c_str(), 0700) == 0 ? d : "";
}

rad::PageOut disk_req(const std::string& dir, int64_t host_budget = 0) {
    rad::PageOut r;
    r.host_budget = host_budget;
    r.dir = dir;
    return r;
}

rad::PageResult page_out_ok(const Paged& a, const rad::PageOut& req = rad::PageOut{}) {
    rad::PageResult res;
    CHECK_OK(rad::dev_page_out(a.owner, req, &res));
    return res;
}

void page_in_exact(Paged& a) {
    CHECK_OK(rad::dev_page_in(a.owner));
    CHECK_EQ(a.first_bad(), -1);
}

}  // namespace

/* Three and a bit chunks, so the last one is short. */
constexpr int64_t kParkBytes = 3 * kParkChunk + (5 << 20);

/* Chunks mapped again at their old addresses and written at once: until the cards' translation
 * caches are flushed in full the writes land nowhere (Linux 7.1 with gfx1201), so the maps are
 * followed by dev_settle_maps's flush before anything writes them. This is the page-in's order:
 * every chunk released, then all mapped, then each written. */
TEST(a_chunk_remapped_right_after_its_release_keeps_what_is_written) {
    if (!need_vmem()) return;
    const int64_t c = kParkChunk;
    const int K = 4;
    rad_dev_set(0);
    const auto* be = rad::active_backend();
    char* res = (char*)be->vmem_reserve(K * c, rad::VMem::granularity());
    CHECK(res != nullptr);
    Stream st;
    std::vector<uint8_t> want((size_t)(K * c));
    fill(want.data(), K * c, 99u);
    DevBuf<uint8_t> h(K * c, RAD_MEM_HOST_PINNED);
    CHECK(h != nullptr);
    for (int round = 0; round < 3; ++round) {
        for (int k = 0; k < K; ++k) CHECK_OK(be->vmem_commit(res + k * c, c));
        for (int k = K - 1; k >= 0; --k) CHECK_OK(be->vmem_decommit(res + k * c, c));
        std::memcpy(h, want.data(), (size_t)(K * c));
        for (int k = 0; k < K; ++k) CHECK_OK(be->vmem_commit(res + k * c, c));
        CHECK_OK(rad::dev_settle_maps());
        for (int k = 0; k < K; ++k) CHECK_OK(rad_memcpy_async(res + k * c, h + k * c, c, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        std::memset(h, 0, (size_t)(K * c));
        CHECK_OK(rad_memcpy_async(h, res, K * c, st.s));
        CHECK_OK(rad_stream_sync(st.s));
        for (int k = 0; k < K; ++k)
            CHECK_EQ(std::memcmp(h + k * c, want.data() + k * c, (size_t)c), 0);
        for (int k = 0; k < K; ++k) CHECK_OK(be->vmem_decommit(res + k * c, c));
    }
    be->vmem_release(res, K * c);
}

TEST(a_parked_allocation_comes_back_exact_from_host_copies) {
    if (!need_vmem_host()) return;
    Paged a(9101, kParkBytes, 11u);
    CHECK(a.d != nullptr);
    CHECK_OK(a.upload());
    CHECK_EQ(a.first_bad(), -1);   /* the round trip itself, before any park */
    const rad::PageResult res = page_out_ok(a);
    CHECK_EQ(res.disk, 0);
    CHECK(res.host >= kParkBytes);
    page_in_exact(a);
}

TEST(a_parked_allocation_comes_back_exact_from_the_disk_tier) {
    if (!need_vmem()) return;
    const std::string dir = park_dir();
    CHECK(!dir.empty());
    Paged a(9102, kParkBytes, 12u);
    CHECK_OK(a.upload());
    const rad::PageOut req = disk_req(dir);
    rad::PageResult res = page_out_ok(a, req);
    CHECK_EQ(res.host, 0);
    CHECK(res.disk >= kParkBytes);
    page_in_exact(a);
    /* Sealed, the disk copy stays good for the next park, which writes nothing. */
    rad::dev_page_seal(a.d);
    (void)page_out_ok(a, req);
    CHECK_OK(rad::dev_page_in(a.owner));
    res = page_out_ok(a, req);
    CHECK_EQ(res.disk, 0);
    CHECK(res.reused >= kParkBytes);
    page_in_exact(a);
}

/* More chunks than a page-out batch (16) and than the read-back's staging ring (16), so buffers
 * are reused on both sides. */
TEST(a_large_parked_allocation_comes_back_exact_from_the_disk_tier) {
    if (!need_vmem()) return;
    const std::string dir = park_dir();
    const int64_t n = 18 * kParkChunk + (3 << 20);
    Paged a(9105, n, 15u);
    CHECK(a.d != nullptr);
    CHECK_OK(a.upload());
    CHECK(page_out_ok(a, disk_req(dir)).disk >= n);
    page_in_exact(a);
}

/* An engine owns several pageable allocations, each with its own page file. */
TEST(two_allocations_of_one_owner_come_back_exact_from_the_disk_tier) {
    if (!need_vmem()) return;
    const std::string dir = park_dir();
    const int64_t n = 6 * kParkChunk + (3 << 20);
    Paged a(9106, n, 21u);
    DevBuf<uint8_t> d2(n / 2, RAD_MEM_DEVICE);   /* same owner: a's scope is current */
    DevBuf<uint8_t> h(n / 2, RAD_MEM_HOST_PINNED);
    CHECK(a.d != nullptr && d2 != nullptr && h != nullptr);
    std::vector<uint8_t> want2((size_t)(n / 2));
    fill(want2.data(), n / 2, 22u);   /* not 20: the filler sets the seed's low bit, so 20 is 21 */
    std::memcpy(h, want2.data(), (size_t)(n / 2));
    CHECK_OK(rad_memcpy_async(d2, h, n / 2, a.s));
    CHECK_OK(rad_stream_sync(a.s));
    CHECK_OK(a.upload());
    CHECK(page_out_ok(a, disk_req(dir)).disk >= n + n / 2);
    page_in_exact(a);
    CHECK_OK(rad_memcpy_async(h, d2, n / 2, a.s));
    CHECK_OK(rad_stream_sync(a.s));
    CHECK_EQ(std::memcmp(h, want2.data(), (size_t)(n / 2)), 0);
}

TEST(a_partial_park_takes_only_what_is_asked_and_comes_back_exact) {
    if (!need_vmem()) return;
    const std::string dir = park_dir();
    Paged a(9103, kParkBytes, 13u);
    CHECK_OK(a.upload());
    const int dev = 0;   /* Paged allocates on card 0 */
    rad::PageOut req = disk_req(dir, kParkChunk);  /* what does not fit goes to disk */
    req.want[dev] = (int64_t)100 << 20;
    rad::PageResult res = page_out_ok(a, req);
    /* Whole chunks, from the top: the short last one and two more, not all four. */
    CHECK(res.freed[dev] >= ((int64_t)100 << 20));
    CHECK(res.freed[dev] < kParkBytes);
    CHECK_EQ(res.host + res.disk, res.freed[dev]);
    CHECK(res.host <= kParkChunk);
    CHECK(res.disk > 0);
    page_in_exact(a);
}

TEST(a_chunk_loaded_from_a_container_parks_against_it) {
    if (!need_vmem()) return;
    const std::string dir = park_dir();
    Paged a(9104, kParkBytes, 14u);
    /* The container holds the bytes at an offset that is not chunk-aligned, as weights are; the
     * last 5 MiB of the allocation never came from it and are zero. */
    const int64_t at = 3 * 4096 + 512, from = kParkBytes - (5 << 20);
    std::memset(a.want.data() + from, 0, (size_t)(kParkBytes - from));
    const std::string path = dir + "/container.bin";
    {
        FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f != nullptr);
        std::vector<uint8_t> pad((size_t)at, 0x7e);
        std::fwrite(pad.data(), 1, pad.size(), f);
        std::fwrite(a.want.data(), 1, (size_t)from, f);
        std::fclose(f);
    }
    CHECK_OK(a.upload());
    const int fid = rad::dev_page_file(path.c_str());
    /* As the load's sweep records it (engine_bringup.cpp): a run as a single piece, and one as
     * strided rows. */
    rad::dev_page_source(a.d, fid, at, (int64_t)100 << 20, 1, 0);
    const int64_t rows = (from - ((int64_t)100 << 20)) / 4096;
    rad::dev_page_source((char*)a.d + ((int64_t)100 << 20), fid, at + ((int64_t)100 << 20), 4096, rows, 4096);
    const rad::PageOut req = disk_req(dir);
    CHECK(page_out_ok(a, req).file >= 3 * kParkChunk);
    page_in_exact(a);
    /* A write since the load: that chunk no longer matches, and goes to disk instead. */
    a.want[70 << 20] ^= 0xff;
    CHECK_OK(a.upload());
    rad::dev_page_invalidate((char*)a.d + (70 << 20), 1);
    CHECK(page_out_ok(a, req).disk >= kParkChunk);
    page_in_exact(a);
}

/* A write into a sealed chunk after a park leaves its copy exact but for the blocks written: the
 * next park moves only those, into the host copy or onto the disk copy. */
TEST(a_write_after_a_park_moves_only_its_blocks_back_out) {
    if (!need_vmem()) return;
    const std::string dir = park_dir();
    CHECK(!dir.empty());
    const int64_t blk = (int64_t)64 << 10;
    /* Two writes: one byte in chunk 1, and 20 bytes across a block boundary in chunk 2. */
    auto scribble = [&](Paged& a, uint8_t x) {
        a.want[(size_t)(70 << 20)] ^= x;
        for (int k = 0; k < 20; ++k) a.want[(size_t)((130 << 20) - 10 + k)] ^= x;
        CHECK_OK(a.upload());
        rad::dev_page_invalidate((char*)a.d + (70 << 20), 1);
        rad::dev_page_invalidate((char*)a.d + (130 << 20) - 10, 20);
    };
    const auto* be = rad::active_backend();
    const int max_host = (be && be->vmem_commit_host && be->vmem_swap) ? 2 : 1;
    for (int host = 0; host < max_host; ++host) {
        Paged a(9107 + host, kParkBytes, 31u + 2 * host);
        CHECK_OK(a.upload());
        rad::dev_page_seal(a.d);
        const rad::PageOut req = disk_req(dir, host ? ((int64_t)1 << 30) : 0);
        (void)page_out_ok(a, req);
        CHECK_OK(rad::dev_page_in(a.owner));
        scribble(a, 0x5a);
        rad::PageResult res = page_out_ok(a, req);
        CHECK_EQ(host ? res.host : res.disk, 3 * blk);
        CHECK_EQ(host ? res.disk : res.host, 0);
        CHECK_EQ(res.reused, res.freed[0] - 3 * blk);   /* the span: kParkBytes rounded up */
        page_in_exact(a);
    }
}

/* An allocation its owner refills (a weights pool and its container) leaves the card with nothing
 * copied, whatever host room or disk tier there is; the page-in maps it back and hands it to the
 * owner, which here writes it again; a page-in that would not hand it back refuses. */
TEST(an_allocation_its_owner_refills_parks_with_no_copy_and_comes_back_to_be_filled) {
    if (!need_vmem()) return;
    const std::string dir = park_dir();
    CHECK(!dir.empty());
    Paged a(9111, kParkBytes, 53u);
    CHECK_OK(a.upload());
    rad::dev_page_seal(a.d);
    rad::dev_page_refilled(a.d);
    CHECK_EQ(rad::dev_page_uncopied(a.owner), 0);
    for (int round = 0; round < 2; ++round) {
        rad::PageResult res = page_out_ok(a, disk_req(dir, (int64_t)1 << 30));
        CHECK_EQ(res.host, 0);
        CHECK_EQ(res.disk, 0);
        CHECK_EQ(res.file, res.freed[0]);
        CHECK(res.freed[0] >= kParkBytes);
        CHECK_EQ(rad::dev_page_in(a.owner), RAD_E_STATE);   /* nobody to fill it */
        std::vector<rad::PageSpan> spans;
        CHECK_OK(rad::dev_page_in(a.owner, &spans));
        REQUIRE_EQ(spans.size(), (size_t)1);                  /* adjacent chunks merged */
        CHECK(spans[0].p == (char*)a.d);
        CHECK(spans[0].bytes >= kParkBytes);
        CHECK_EQ(spans[0].device, 0);
        CHECK_OK(a.upload());
        CHECK_EQ(a.first_bad(), -1);
    }
    /* A partial park takes chunks from the top (the short last one, then a whole one) and hands
     * back only those. */
    rad::PageOut part;
    part.want[0] = kParkChunk;
    rad::PageResult res = page_out_ok(a, part);
    CHECK(res.file >= kParkChunk);
    CHECK(res.file < res.freed[0] + 1 && res.file < kParkBytes);
    std::vector<rad::PageSpan> spans;
    CHECK_OK(rad::dev_page_in(a.owner, &spans));
    REQUIRE_EQ(spans.size(), (size_t)1);
    CHECK_EQ(spans[0].bytes, res.file);
    CHECK(spans[0].p > (char*)a.d);
    CHECK_OK(a.upload());
    CHECK_EQ(a.first_bad(), -1);
}

/* With a refill budget (park: {weights: ram}), an allocation its owner refills takes host copies
 * instead of leaving with an unmap: the page-in copies it back and hands nothing to the owner; the
 * kept copy makes the next park a swap, and a write since is patched in. Past the budget, chunks
 * leave with an unmap as without one, and come back to be filled. */
TEST(a_refilled_allocation_with_a_refill_budget_parks_to_host_memory) {
    if (!need_vmem_host()) return;
    Paged a(9126, kParkBytes, 67u);
    CHECK_OK(a.upload());
    rad::dev_page_seal(a.d);
    rad::dev_page_refilled(a.d);
    rad::PageOut req;
    req.refill_budget = (int64_t)1 << 30;
    rad::PageResult res = page_out_ok(a, req);
    CHECK(res.host >= kParkBytes);
    CHECK_EQ(res.file, 0);
    CHECK_EQ(res.disk, 0);
    CHECK_EQ(rad::dev_page_fillable(a.owner), 0);
    std::vector<rad::PageSpan> spans;
    CHECK_OK(rad::dev_page_in(a.owner, &spans));
    CHECK(spans.empty());
    CHECK_EQ(a.first_bad(), -1);
    /* Kept: the next park copies nothing. */
    res = page_out_ok(a, req);
    CHECK_EQ(res.reused, res.freed[0]);
    CHECK_EQ(res.host, 0);
    CHECK_OK(rad::dev_page_in(a.owner, &spans));
    CHECK(spans.empty());
    CHECK_EQ(a.first_bad(), -1);
    /* A write since: only its block moves into the kept copy. */
    a.want[(size_t)(70 << 20)] ^= 0x33;
    CHECK_OK(a.upload());
    rad::dev_page_invalidate((char*)a.d + (70 << 20), 1);
    res = page_out_ok(a, req);
    CHECK_EQ(res.host, (int64_t)64 << 10);
    CHECK_EQ(res.file, 0);
    CHECK_OK(rad::dev_page_in(a.owner, &spans));
    CHECK(spans.empty());
    CHECK_EQ(a.first_bad(), -1);
    /* Without a budget the kept copy still serves an exact chunk (the swap), as before. */
    res = page_out_ok(a);
    CHECK_EQ(res.reused, res.freed[0]);
    CHECK_OK(rad::dev_page_in(a.owner, &spans));
    CHECK_EQ(a.first_bad(), -1);
}

TEST(a_refill_budget_short_of_the_allocation_copies_what_fits_and_unmaps_the_rest) {
    if (!need_vmem_host()) return;
    Paged a(9127, kParkBytes, 71u);
    CHECK_OK(a.upload());
    rad::dev_page_seal(a.d);
    rad::dev_page_refilled(a.d);
    rad::PageOut req;
    req.refill_budget = 2 * kParkChunk;
    rad::PageResult res = page_out_ok(a, req);
    /* From the top down: the short last chunk (its span rounded up to the mapping granularity)
     * and one whole one fit, the next does not. */
    CHECK(res.host > kParkChunk && res.host < 2 * kParkChunk);
    CHECK(res.file > 0);
    CHECK_EQ(res.host + res.file, res.freed[0]);
    std::vector<rad::PageSpan> spans;
    CHECK_OK(rad::dev_page_in(a.owner, &spans));
    CHECK(!spans.empty());
    int64_t handed = 0;
    for (const auto& s : spans) handed += s.bytes;
    CHECK_EQ(handed, res.file);
    CHECK_OK(a.upload());   /* the owner fills what it was handed (here: all of it, as the test can) */
    CHECK_EQ(a.first_bad(), -1);
    /* The host budget bounds the refill budget too. */
    Paged b(9128, kParkBytes, 73u);
    CHECK_OK(b.upload());
    rad::dev_page_seal(b.d);
    rad::dev_page_refilled(b.d);
    rad::PageOut tight;
    tight.refill_budget = (int64_t)1 << 30;
    tight.host_budget = kParkChunk;
    res = page_out_ok(b, tight);
    CHECK(res.host > 0 && res.host < kParkChunk);   /* the short chunk alone */
    spans.clear();
    CHECK_OK(rad::dev_page_in(b.owner, &spans));
    CHECK_OK(b.upload());
    CHECK_EQ(b.first_bad(), -1);
}

/* Runtime LoRA state is a mutable arena allocation, separate from the container-backed base
 * weights. Refilling base weights must neither discard nor overwrite the occupied adapter. */
TEST(container_weights_and_mutable_adapters_survive_park_and_refill) {
    if (!need_vmem_host()) return;
    Paged weights(9125, kParkChunk + (3 << 20), 63u);
    Paged adapter(9125, kParkChunk + (1 << 20), 79u);
    REQUIRE(weights.d && adapter.d);
    CHECK_OK(weights.upload());
    rad::dev_page_seal(weights.d);
    rad::dev_page_refilled(weights.d);
    for (int round = 0; round < 2; ++round) {
        fill(adapter.want.data(), adapter.n, (uint32_t)(79 + 2 * round));
        CHECK_OK(adapter.upload());
        const rad::PageResult result = page_out_ok(weights, disk_req("", (int64_t)1 << 30));
        CHECK(result.file >= weights.n);
        CHECK(result.host >= adapter.n);
        CHECK(result.host < weights.n + adapter.n);
        CHECK_EQ(result.disk, 0);
        std::vector<rad::PageSpan> refill;
        CHECK_OK(rad::dev_page_in(weights.owner, &refill));
        REQUIRE_EQ(refill.size(), (size_t)1);
        CHECK(refill[0].p == (char*)weights.d);
        CHECK(refill[0].bytes >= weights.n);
        CHECK_EQ(adapter.first_bad(), -1);       /* its slot bytes already came back independently */
        CHECK_OK(weights.upload());             /* the owner supplies the original base weights */
        CHECK_EQ(weights.first_bad(), -1);
        CHECK_EQ(adapter.first_bad(), -1);
    }
}

/* A host fill of an allocation its owner refills: host memory mapped at its parked chunks, filled by
 * the owner (here a copy from the card's side, as the refill's DMA writes it), comes back over the
 * link with nothing handed back; the copy stays exact, so the next park leaves by the swap; once
 * the host copies are dropped the chunks are the owner's to refill again. */
TEST(a_refilled_allocation_fills_into_host_memory_and_keeps_that_copy) {
    if (!need_vmem_host()) return;
    Paged a(9113, kParkBytes, 59u);
    CHECK_OK(a.upload());
    rad::dev_page_seal(a.d);
    rad::dev_page_refilled(a.d);
    (void)page_out_ok(a);
    const std::vector<rad::PageSpan> pend = rad::dev_page_refill_chunks(a.owner);
    CHECK_EQ(pend.size(), (size_t)4);
    CHECK(rad::dev_page_fillable(a.owner) >= kParkBytes);
    CHECK_OK(rad::dev_page_fill_begin(a.owner, pend));
    CHECK_OK(a.upload());   /* into the host memory now mapped at the chunks */
    rad::dev_page_fill_end(a.owner, pend, true);
    CHECK_EQ(rad::dev_page_fillable(a.owner), 0);
    CHECK(rad::dev_page_refill_chunks(a.owner).empty());
    std::vector<rad::PageSpan> spans;
    CHECK_OK(rad::dev_page_in(a.owner, &spans));
    CHECK(spans.empty());
    CHECK_EQ(a.first_bad(), -1);
    /* The kept copy is exact: the park swaps, copies nothing, and the restore copies it back. */
    rad::PageResult res = page_out_ok(a);
    CHECK_EQ(res.reused, res.freed[0]);
    CHECK_EQ(res.file, 0);
    CHECK_EQ(res.host, 0);
    CHECK_OK(rad::dev_page_in(a.owner, &spans));
    CHECK(spans.empty());
    CHECK_EQ(a.first_bad(), -1);
    /* Dropped while parked, the copies leave the chunks to the owner again. */
    (void)page_out_ok(a);
    CHECK(rad::dev_page_drop_host(a.owner) >= kParkBytes);
    CHECK_EQ(rad::dev_page_refill_chunks(a.owner).size(), (size_t)4);
    CHECK_OK(rad::dev_page_in(a.owner, &spans));
    REQUIRE_EQ(spans.size(), (size_t)1);
    CHECK_OK(a.upload());
    CHECK_EQ(a.first_bad(), -1);
    /* A fill that fails gives its host memory back and leaves the chunks to be refilled. */
    (void)page_out_ok(a);
    const int64_t host0 = rad::dev_page_host_bytes();
    const std::vector<rad::PageSpan> again = rad::dev_page_refill_chunks(a.owner);
    CHECK_OK(rad::dev_page_fill_begin(a.owner, again));
    CHECK(rad::dev_page_host_bytes() >= host0 + kParkBytes);
    rad::dev_page_fill_end(a.owner, again, false);
    CHECK_EQ(rad::dev_page_host_bytes(), host0);
    CHECK_EQ(rad::dev_page_refill_chunks(a.owner).size(), (size_t)4);
    spans.clear();
    CHECK_OK(rad::dev_page_in(a.owner, &spans));
    CHECK_EQ(spans.size(), (size_t)1);
    CHECK_OK(a.upload());
    CHECK_EQ(a.first_bad(), -1);
}

/* Parked to host memory, the allocation stays mapped at its address: the card reads it and writes
 * it there, over the link, and a restore brings back what was written meanwhile. A second park
 * of the sealed allocation, its host copy kept, leaves by a swap of mappings and copies nothing. */
TEST(a_parked_chunk_is_read_and_written_in_place_from_host_memory) {
    if (!need_vmem_host()) return;
    Paged a(9109, kParkBytes, 41u);
    CHECK_OK(a.upload());
    rad::dev_page_seal(a.d);
    const rad::PageOut req = disk_req("", (int64_t)1 << 30);
    rad::PageResult res = page_out_ok(a, req);
    CHECK(res.host >= kParkBytes);
    CHECK(rad::dev_page_host_bytes() >= kParkBytes);
    CHECK_EQ(a.first_bad(), -1);            /* read in place, out of host memory */
    a.want[(size_t)(100 << 20)] ^= 0x3c;    /* written in place */
    CHECK_OK(a.upload());
    rad::dev_page_invalidate((char*)a.d + (100 << 20), 1);
    page_in_exact(a);
    res = page_out_ok(a, req);
    CHECK_EQ(res.host, 0);
    CHECK_EQ(res.reused, res.freed[0]);
    page_in_exact(a);
    /* The kept copies go; the host memory with them. */
    const int64_t before = rad::dev_page_host_bytes();
    CHECK(rad::dev_page_drop_copies(a.owner) >= kParkBytes);
    CHECK(rad::dev_page_host_bytes() <= before - kParkBytes);
}

/* A live restore leaves a sealed allocation's chunks in host memory, read in place; promotion
 * moves them onto the card in a quiet window. A write that lands between the promotion's copy and
 * its swap (here, inside the quiet hook before the swap runs) is copied again, not lost. */
TEST(a_live_restore_serves_from_host_memory_until_promoted) {
    if (!need_vmem_host()) return;
    Paged a(9110, kParkBytes, 51u);
    CHECK_OK(a.upload());
    rad::dev_page_seal(a.d);
    const rad::PageOut req = disk_req("", (int64_t)1 << 30);
    rad::PageResult res = page_out_ok(a, req);
    int64_t left = 0;
    CHECK_OK(rad::dev_page_in_live(a.owner, &left));
    CHECK_EQ(left, res.freed[0]);
    CHECK_EQ(rad::dev_page_live_bytes(a.owner), left);
    CHECK_EQ(a.first_bad(), -1);
    bool wrote = false;
    auto quiet = [&](const std::function<int()>& fn) -> int {
        if (!wrote) {
            wrote = true;
            a.want[(size_t)(10 << 20)] ^= 0x77;
            if (a.upload() < 0) return RAD_E_DEVICE;
            rad::dev_page_invalidate((char*)a.d + (10 << 20), 1);
        }
        return fn();
    };
    /* One chunk at a time: the write lands in the first. */
    int64_t moved = 0;
    for (int k = 0; k < 8; ++k) {
        const int64_t n = rad::dev_page_promote(a.owner, kParkChunk, quiet);
        CHECK(n >= 0);
        if (n <= 0) break;
        moved += n;
    }
    CHECK_EQ(moved, left);
    CHECK_EQ(rad::dev_page_live_bytes(a.owner), 0);
    CHECK_EQ(a.first_bad(), -1);
    /* Promoted with its host copy kept: the next park is a swap. */
    CHECK_EQ(page_out_ok(a, req).host, 0);
    page_in_exact(a);
}

/* Parked to the disk tier alone, then read into host memory while it waits: the chunks are
 * readable in place there, and the restore copies them over the link. */
TEST(a_chunk_parked_on_the_drive_fills_into_host_memory_and_comes_back_exact) {
    if (!need_vmem_host()) return;
    const std::string dir = park_dir();
    CHECK(!dir.empty());
    Paged a(9111, kParkBytes, 61u);
    CHECK_OK(a.upload());
    rad::PageResult res = page_out_ok(a, disk_req(dir));
    CHECK_EQ(res.host, 0);
    const int64_t out = res.freed[0];
    CHECK_EQ(rad::dev_page_fillable(a.owner), out);
    const int64_t held = rad::dev_page_host_bytes();
    /* One chunk, then the rest. */
    CHECK_EQ(rad::dev_page_fill_host(a.owner, 1), kParkChunk);
    CHECK_EQ(rad::dev_page_fillable(a.owner), out - kParkChunk);
    CHECK_EQ(rad::dev_page_fill_host(a.owner, INT64_MAX), out - kParkChunk);
    CHECK_EQ(rad::dev_page_fillable(a.owner), 0);
    CHECK_EQ(rad::dev_page_fill_host(a.owner, INT64_MAX), 0);
    CHECK_EQ(rad::dev_page_host_bytes() - held, out);
    CHECK_EQ(a.first_bad(), -1);   /* read in place from host memory */
    page_in_exact(a);
    CHECK_EQ(rad::dev_page_host_bytes(), held);
}

/* A chunk read in place from host memory and written there (a live restore after a fill from the
 * drive) has its host copy as its only exact one: the drive's copy is stale. Promoted onto the
 * card and its host copy then let go, the next park writes it again rather than unmapping it
 * against the drive, and it comes back with the write. */
TEST(a_chunk_written_in_place_does_not_go_out_against_its_stale_drive_copy) {
    if (!need_vmem_host()) return;
    const std::string dir = park_dir();
    CHECK(!dir.empty());
    Paged a(9112, kParkBytes, 71u);
    CHECK_OK(a.upload());
    rad::dev_page_seal(a.d);
    const rad::PageOut req = disk_req(dir);
    const int64_t out = page_out_ok(a, req).freed[0];
    CHECK_EQ(rad::dev_page_fill_host(a.owner, INT64_MAX), out);
    int64_t left = 0;
    CHECK_OK(rad::dev_page_in_live(a.owner, &left));
    CHECK_EQ(left, out);
    a.want[(size_t)(10 << 20)] ^= 0x5a;    /* written in place, in host memory */
    CHECK_OK(a.upload());
    rad::dev_page_invalidate((char*)a.d + (10 << 20), 1);
    int64_t moved = 0;
    for (int k = 0; k < 64; ++k) {
        const int64_t n = rad::dev_page_promote(a.owner, INT64_MAX,
                                                [](const std::function<int()>& fn) { return fn(); });
        CHECK(n >= 0);
        if (n <= 0) break;
        moved += n;
    }
    CHECK_EQ(moved, left);
    CHECK_EQ(a.first_bad(), -1);
    (void)rad::dev_page_drop_copies(a.owner);
    CHECK(page_out_ok(a, req).disk >= kParkChunk);   /* the written chunk, at least, went to the drive again */
    page_in_exact(a);
}

/* Granules mapped and unmapped at random, so the physical pages a freed granule held come back
 * under other addresses and addresses come back on other pages: each live granule must hold only
 * what was last written to it. On Linux 7.1 with gfx1201 an address mapped again kept its previous
 * page until the cards' translations were flushed in full (dev_settle_maps, which VMem::commit
 * runs): two live granules then shared a page and one's writes showed in the other. A process that
 * opens the render node meanwhile (rocm-smi) made the alias far more frequent, so this is also run
 * beside one. */
TEST(granules_remapped_at_random_never_share_a_page) {
    if (!need_vmem()) return;
    const int64_t g = rad::VMem::granularity();
    constexpr int kGranules = 128, kCycles = 1000;
    /* Each granule's head and tail are written and read back: a page two granules share shows
     * at both ends. */
    constexpr int64_t kProbe = 4096;
    rad_dev_set(0);
    rad::VMem v;
    CHECK_OK(v.reserve(kGranules * g));
    RadStream s = nullptr;
    CHECK_OK(rad_stream_create(&s, 0));
    uint32_t* stage = static_cast<uint32_t*>(rad_dev_alloc(kProbe, RAD_MEM_HOST_PINNED));
    uint32_t* back = static_cast<uint32_t*>(rad_dev_alloc(kGranules * 2 * kProbe, RAD_MEM_HOST_PINNED));
    CHECK(stage && back);
    std::vector<uint32_t> tag(kGranules, 0);   /* the word a live granule holds; 0: unmapped */
    uint32_t next = 1;
    std::mt19937 rng(20261106u);
    char* const base = static_cast<char*>(v.base());
    auto map = [&](int i) -> int {
        if (const int rc = v.commit(i * g, g); rc < 0) return rc;
        tag[i] = next++;
        std::fill(stage, stage + kProbe / 4, tag[i]);
        if (const int rc = rad_memcpy_async(base + i * g, stage, kProbe, s); rc < 0) return rc;
        if (const int rc = rad_memcpy_async(base + (i + 1) * g - kProbe, stage, kProbe, s); rc < 0) return rc;
        return rad_stream_sync(s);
    };
    for (int i = 0; i < kGranules; i += 2) CHECK_OK(map(i));
    int bad = 0, first_bad_cycle = -1, first_bad_granule = -1;
    for (int c = 0; c < kCycles && bad == 0; ++c) {
        std::vector<int> live, dead;
        for (int i = 0; i < kGranules; ++i) (tag[i] ? live : dead).push_back(i);
        if (!live.empty() && (dead.empty() || rng() % 2)) {
            const int i = live[rng() % live.size()];
            CHECK_OK(v.decommit(i * g, g));
            tag[i] = 0;
            continue;
        }
        CHECK_OK(map(dead[rng() % dead.size()]));
        /* Every live granule's head and tail, in one batch. */
        int k = 0;
        for (int i = 0; i < kGranules; ++i) {
            if (!tag[i]) continue;
            char* dst = reinterpret_cast<char*>(back) + (int64_t)k * 2 * kProbe;
            CHECK_OK(rad_memcpy_async(dst, base + i * g, kProbe, s));
            CHECK_OK(rad_memcpy_async(dst + kProbe, base + (i + 1) * g - kProbe, kProbe, s));
            ++k;
        }
        CHECK_OK(rad_stream_sync(s));
        k = 0;
        for (int i = 0; i < kGranules; ++i) {
            if (!tag[i]) continue;
            const uint32_t* w = back + (int64_t)k * 2 * kProbe / 4;
            for (int64_t j = 0; j < 2 * kProbe / 4; ++j)
                if (w[j] != tag[i]) {
                    if (bad++ == 0) { first_bad_cycle = c; first_bad_granule = i; }
                    break;
                }
            ++k;
        }
    }
    if (bad) fprintf(stderr, "    %d granule(s) held another's bytes, first granule %d at cycle %d\n", bad,
                     first_bad_granule, first_bad_cycle);
    CHECK_EQ(bad, 0);
    rad_dev_free(stage, RAD_MEM_HOST_PINNED);
    rad_dev_free(back, RAD_MEM_HOST_PINNED);
    rad_stream_destroy(s);
}

/* dev_page_trim_scratch drops idle pinned staging and pageable scratch buffers (#718). */
TEST(dev_page_trim_scratch_releases_idle_buffers) {
    (void)rad::dev_page_trim_scratch();
    CHECK_EQ(rad::dev_page_trim_scratch(), 0);
}

/* Played stretches interspersed with live dispatches (publish()) across ring laps, as a recorded
 * decode pass interleaves tape_play with live table refreshes. Ordering must hold across every
 * PlayRun::ring() <-> publish() handoff without stalling or staling arguments. */
TEST(interleaved_tape_play_and_live_copies_stay_ordered_past_ring_laps) {
    if (std::strcmp(rad::device_backend_name(), "aql") != 0) {
        radtest::skip("tapes run on the AQL backend only");
        return;
    }
    constexpr int64_t kWords = 64, kBytes = kWords * (int64_t)sizeof(uint32_t);
    constexpr int kRounds = 1200;
    Stream st;
    REQUIRE(st.s);

    DevBuf<uint32_t> src(kWords, RAD_MEM_DEVICE);
    DevBuf<uint32_t> tmp(kWords, RAD_MEM_DEVICE);
    DevBuf<uint32_t> dst(kWords, RAD_MEM_DEVICE);
    DevBuf<uint32_t> stage(kWords, RAD_MEM_HOST_PINNED);
    DevBuf<uint32_t> back(kWords, RAD_MEM_HOST_PINNED);
    REQUIRE(src && tmp && dst && stage && back);

    for (int64_t i = 0; i < kWords; ++i) stage[i] = (uint32_t)(0x4000u + i);
    CHECK_OK(rad_memcpy_async(src, stage, kBytes, st.s));
    CHECK_OK(rad_memset_async(tmp, 0, kBytes, st.s));
    CHECK_OK(rad_memset_async(dst, 0, kBytes, st.s));
    CHECK_OK(rad_stream_sync(st.s));

    rad_dev_chain_infer(2);
    CHECK_OK(rad::tape_begin());
    for (int k = 0; k < 4; ++k) CHECK_OK(rad_memcpy_async(tmp, src, kBytes, st.s));
    rad::RadTape t = rad::tape_end(true);
    CHECK_OK(rad_stream_sync(st.s));
    REQUIRE(t != nullptr);
    const int nrec = rad::tape_len(t);
    CHECK(nrec >= 4);
    for (int i = 1; i < nrec; ++i)
        if ((i & 1) == 0) rad::tape_set_overlap(t, i, true);

    /* Alternate short played stretches with live dispatches (>5k packets, past one 4096-entry lap). */
    for (int r = 0; r < kRounds; ++r) {
        CHECK_OK(rad::tape_play(t, 0, nrec / 2));
        CHECK_OK(rad_memcpy_async(dst, tmp, kBytes, st.s));
        CHECK_OK(rad::tape_play(t, nrec / 2, nrec));
        CHECK_OK(rad_memcpy_async(dst, tmp, kBytes, st.s));
    }
    CHECK_OK(rad_memcpy_async(back, dst, kBytes, st.s));
    CHECK_OK(rad_stream_sync(st.s));
    rad::tape_destroy(t);
    rad_dev_chain_infer(0);

    int bad = 0;
    for (int64_t i = 0; i < kWords; ++i) bad += (back[i] != stage[i]);
    CHECK_EQ(bad, 0);
}

TEST(rad_memset_async_rejects_negative_bytes) {
    Stream st;
    REQUIRE(st.s);
    DevBuf<uint8_t> dst(256, RAD_MEM_DEVICE);
    REQUIRE(dst);
    CHECK_EQ(rad_memset_async(dst, 0x55, -16, st.s), RAD_E_INVAL);
    CHECK_EQ(rad_memset_async(dst, 0x55, -1, st.s), RAD_E_INVAL);
    CHECK_OK(rad_memset_async(dst, 0x55, 0, st.s));
    CHECK_OK(rad_stream_sync(st.s));
}

TEST(event_sync_concurrent_with_rerecord_never_hangs) {
    Stream st;
    REQUIRE(st.s);
    DevBuf<uint8_t> dst(4096, RAD_MEM_DEVICE);
    REQUIRE(dst);
    RadEvent ev = nullptr;
    REQUIRE_EQ(rad_event_create(&ev), RAD_OK);
    std::atomic<bool> stop{ false };
    std::thread syncer([&] {
        while (!stop.load(std::memory_order_acquire)) {
            (void)rad_event_sync(ev);
        }
    });
    for (int i = 0; i < 200; ++i) {
        CHECK_OK(rad_memset_async(dst, i & 0xff, 4096, st.s));
        CHECK_OK(rad_event_record(ev, st.s));
        if ((i & 7) == 7) CHECK_OK(rad_event_sync(ev));
    }
    CHECK_OK(rad_stream_sync(st.s));
    stop.store(true, std::memory_order_release);
    syncer.join();
    rad_event_destroy(ev);
}

/* A stalled engine's verdict must trip dev_stuck_ms() even while another engine keeps advancing
 * queues in the same process, and must clear once the stalled engine drains. */
TEST(a_stalled_engine_trips_stuck_ms_while_another_advances) {
    if (std::strcmp(rad::device_backend_name(), "aql") != 0)
        SKIP("the AQL backend tracks per-engine queue stalls");
    const int64_t saved_exit = rad::dev_stuck_exit_ms.exchange(0, std::memory_order_acq_rel);
    const bool saved_ready = rad::dev_engine_ready.exchange(false, std::memory_order_acq_rel);

    RadStream sa = nullptr, sb = nullptr;
    {
        rad::EngineScope es(101, "stuck-test-a");
        REQUIRE_EQ(rad_stream_create(&sa, 0), RAD_OK);
    }
    {
        rad::EngineScope es(102, "stuck-test-b");
        REQUIRE_EQ(rad_stream_create(&sb, 0), RAD_OK);
    }
    DevBuf<uint8_t> ba(4096, RAD_MEM_DEVICE), bb(4096, RAD_MEM_DEVICE);
    REQUIRE(ba && bb);

    void* gate = nullptr;
    RadEvent ev = nullptr;
    REQUIRE_EQ(rad_event_create(&ev), RAD_OK);
    {
        rad::EngineScope es(101, "stuck-test-a");
        REQUIRE_EQ(rad_stream_gate(sa, &gate), RAD_OK);
        REQUIRE_EQ(rad_memset_async(ba, 1, 4096, sa), RAD_OK);
        REQUIRE_EQ(rad_event_record(ev, sa), RAD_OK);
    }

    std::atomic<bool> stop_b{false};
    std::atomic<int>  rc_a{RAD_OK};
    std::thread waiter([&] {
        rad::EngineScope es(101, "stuck-test-a");
        rc_a.store(rad_event_sync(ev), std::memory_order_release);
    });
    std::thread mover([&] {
        rad::EngineScope es(102, "stuck-test-b");
        int iter = 0;
        while (!stop_b.load(std::memory_order_acquire)) {
            (void)rad_memset_async(bb, (++iter) & 0xff, 4096, sb);
            (void)rad_stream_sync(sb);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    int64_t seen_stuck = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(14);
    while (std::chrono::steady_clock::now() < deadline) {
        seen_stuck = rad::dev_stuck_ms();
        if (seen_stuck > 0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }

    CHECK_OK(rad_gate_open(gate));
    waiter.join();
    stop_b.store(true, std::memory_order_release);
    mover.join();

    CHECK(seen_stuck >= 5000);
    CHECK_EQ(rc_a.load(std::memory_order_acquire), RAD_OK);
    CHECK_EQ(rad::dev_stuck_ms(), (int64_t)0);

    rad_event_destroy(ev);
    rad_stream_destroy(sa);
    rad_stream_destroy(sb);
    rad::dev_engine_ready.store(saved_ready, std::memory_order_release);
    rad::dev_stuck_exit_ms.store(saved_exit, std::memory_order_release);
}

RAD_TEST_MAIN_HOST_KARGS()
