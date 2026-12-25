/* async_dma_guard_test.cpp -- Exercises real asynchronous host stream gates (rad_stream_gate /
 * rad_gate_open), cross-stream event fences (rad_event_wait), delayed DMA copy/memset completion,
 * and concurrent stream lifecycle stress. Designed to run cleanly under both default and
 * ASan/TSan builds so unfenced DMA UAFs and stream races surface deterministically on CPU. */
#include "rad_test.h"
#include "device/device.h"
#include "engine_priv.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

using namespace rad;

/* 1. Queued memcpy behind a closed rad_stream_gate MUST NOT execute before rad_gate_open,
 *    and MUST complete cleanly with exact bytes once the gate opens from another thread. */
TEST(gated_async_memcpy_respects_fence_and_completes_after_gate_opens) {
    RadStream s = nullptr;
    RadEvent ev = nullptr;
    REQUIRE_OK(rad_stream_create(&s, 0));
    REQUIRE_OK(rad_event_create(&ev));

    constexpr size_t kBytes = 65536;
    void* src = rad_dev_alloc(kBytes, RAD_MEM_HOST_PINNED);
    void* dst = rad_dev_alloc(kBytes, RAD_MEM_DEVICE);
    REQUIRE(src != nullptr && dst != nullptr);
    std::memset(src, 0x5A, kBytes);
    std::memset(dst, 0x11, kBytes);

    void* gate = nullptr;
    REQUIRE_OK(rad_stream_gate(s, &gate));
    REQUIRE_OK(rad_memcpy_async(dst, src, (int64_t)kBytes, s));
    REQUIRE_OK(rad_event_record(ev, s));

    /* While the gate is closed, the event is pending (0) and dst must NOT yet hold src bytes. */
    CHECK_EQ(rad_event_query(ev), 0);
    CHECK_EQ(static_cast<const uint8_t*>(dst)[0], (uint8_t)0x11);

    /* Release the gate asynchronously from a background thread (simulating delayed GPU DMA). */
    std::atomic<bool> opened{ false };
    std::thread releaser([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        opened.store(true, std::memory_order_release);
        (void)rad_gate_open(gate);
    });

    REQUIRE_OK(rad_event_sync(ev));
    CHECK(opened.load(std::memory_order_acquire));
    CHECK_EQ(rad_event_query(ev), 1);
    releaser.join();

    /* Every byte must now match src. */
    const auto* out = static_cast<const uint8_t*>(dst);
    for (size_t i = 0; i < kBytes; ++i) {
        if (out[i] != 0x5A) { CHECK_EQ(out[i], (uint8_t)0x5A); break; }
    }
    CHECK_EQ(out[kBytes - 1], (uint8_t)0x5A);

    rad_event_destroy(ev);
    rad_stream_destroy(s);
    rad_dev_free(src, RAD_MEM_HOST_PINNED);
    rad_dev_free(dst, RAD_MEM_DEVICE);
}

/* 2. Cross-stream event ordering: stream B waiting on stream A's event behind a closed gate
 *    must NOT run its dependent copy until stream A's producer copy finishes. */
TEST(cross_stream_event_wait_serializes_producer_and_consumer_dma) {
    RadStream s_prod = nullptr, s_cons = nullptr;
    RadEvent ev_prod = nullptr, ev_cons = nullptr;
    REQUIRE_OK(rad_stream_create(&s_prod, 0));
    REQUIRE_OK(rad_stream_create(&s_cons, 0));
    REQUIRE_OK(rad_event_create(&ev_prod));
    REQUIRE_OK(rad_event_create(&ev_cons));

    constexpr size_t kBytes = 16384;
    void* src = rad_dev_alloc(kBytes, RAD_MEM_HOST_PINNED);
    void* mid = rad_dev_alloc(kBytes, RAD_MEM_DEVICE);
    void* dst = rad_dev_alloc(kBytes, RAD_MEM_DEVICE);
    REQUIRE(src != nullptr && mid != nullptr && dst != nullptr);
    std::memset(src, 0x3C, kBytes);
    std::memset(mid, 0x00, kBytes);
    std::memset(dst, 0xEE, kBytes);

    void* gate = nullptr;
    REQUIRE_OK(rad_stream_gate(s_prod, &gate));
    REQUIRE_OK(rad_memcpy_async(mid, src, (int64_t)kBytes, s_prod));
    REQUIRE_OK(rad_event_record(ev_prod, s_prod));

    /* Consumer stream waits on producer event before copying mid -> dst. */
    REQUIRE_OK(rad_event_wait(s_cons, ev_prod));
    REQUIRE_OK(rad_memcpy_async(dst, mid, (int64_t)kBytes, s_cons));
    REQUIRE_OK(rad_event_record(ev_cons, s_cons));

    CHECK_EQ(rad_event_query(ev_prod), 0);
    CHECK_EQ(rad_event_query(ev_cons), 0);
    CHECK_EQ(static_cast<const uint8_t*>(dst)[0], (uint8_t)0xEE);

    REQUIRE_OK(rad_gate_open(gate));
    REQUIRE_OK(rad_event_sync(ev_cons));
    CHECK_EQ(rad_event_query(ev_prod), 1);
    CHECK_EQ(rad_event_query(ev_cons), 1);
    CHECK_EQ(static_cast<const uint8_t*>(dst)[0], (uint8_t)0x3C);
    CHECK_EQ(static_cast<const uint8_t*>(dst)[kBytes - 1], (uint8_t)0x3C);

    rad_event_destroy(ev_prod);
    rad_event_destroy(ev_cons);
    rad_stream_destroy(s_prod);
    rad_stream_destroy(s_cons);
    rad_dev_free(src, RAD_MEM_HOST_PINNED);
    rad_dev_free(mid, RAD_MEM_DEVICE);
    rad_dev_free(dst, RAD_MEM_DEVICE);
}

/* 3. Concurrent stream lifecycle + async copy/memset + event sync stress (TSan/ASan race probe). */
TEST(concurrent_streams_async_copies_and_event_waits_are_race_free) {
    constexpr int kThreads = 4;
    constexpr int kIters = 16;
    std::atomic<int> failures{ 0 };

    std::vector<std::thread> workers;
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t] {
            RadStream s = nullptr;
            RadEvent ev = nullptr;
            if (rad_stream_create(&s, 0) != RAD_OK || rad_event_create(&ev) != RAD_OK) {
                failures.fetch_add(1);
                return;
            }
            constexpr size_t kN = 8192;
            void* a = rad_dev_alloc(kN, RAD_MEM_HOST_PINNED);
            void* b = rad_dev_alloc(kN, RAD_MEM_DEVICE);
            if (!a || !b) { failures.fetch_add(1); return; }
            for (int it = 0; it < kIters; ++it) {
                const uint8_t val = (uint8_t)((t * 31 + it + 1) & 0xFF);
                std::memset(a, val, kN);
                void* gate = nullptr;
                if (rad_stream_gate(s, &gate) != RAD_OK ||
                    rad_memset_async(b, 0, (int64_t)kN, s) != RAD_OK ||
                    rad_memcpy_async(b, a, (int64_t)kN, s) != RAD_OK ||
                    rad_event_record(ev, s) != RAD_OK ||
                    rad_gate_open(gate) != RAD_OK ||
                    rad_event_sync(ev) != RAD_OK) {
                    failures.fetch_add(1);
                    break;
                }
                if (static_cast<const uint8_t*>(b)[kN - 1] != val) {
                    failures.fetch_add(1);
                    break;
                }
            }
            rad_event_destroy(ev);
            rad_stream_destroy(s);
            rad_dev_free(a, RAD_MEM_HOST_PINNED);
            rad_dev_free(b, RAD_MEM_DEVICE);
        });
    }
    for (auto& w : workers) w.join();
    CHECK_EQ(failures.load(), 0);
}

/* 4. Audit 51 / a93c1ef3 / Bug #6: TpStepLock + TpCardPause concurrency contract under TSan.
 *    - Per-card TpStepLock is exclusive for both TP=1 and TP>=2 so co-resident GPU queues never
 *      overlap on the same card (preventing gfx1201 MES CWSR preemption hazards).
 *    - While a remapper holds TpCardPause, ZERO workers may be active inside TpStepLock!
 *    - Overlapping multi-card TpStepLock({0, 1}) and TpCardPause({1, 0}) must never deadlock. */
TEST(tp_step_lock_and_card_pause_exclude_vmem_remaps_under_concurrency) {
    TpGateActive g0({ 0 });
    TpGateActive g1({ 0, 1 });

    std::atomic<int> active_on_0{ 0 };
    std::atomic<int> violations{ 0 };
    std::atomic<bool> stop{ false };

    /* 3 TP=1 worker threads stepping on card 0. */
    std::vector<std::thread> workers;
    for (int t = 0; t < 3; ++t) {
        workers.emplace_back([&] {
            for (int it = 0; it < 200 && !stop.load(std::memory_order_relaxed); ++it) {
                TpStepLock lk({ 0 }, /*acquire=*/true);
                if (active_on_0.fetch_add(1, std::memory_order_acq_rel) != 0)
                    violations.fetch_add(1, std::memory_order_relaxed);
                std::this_thread::yield();
                active_on_0.fetch_sub(1, std::memory_order_acq_rel);
            }
        });
    }
    /* 1 TP=2 worker stepping on {0, 1}. */
    workers.emplace_back([&] {
        for (int it = 0; it < 150 && !stop.load(std::memory_order_relaxed); ++it) {
            TpStepLock lk({ 0, 1 }, /*acquire=*/true);
            if (active_on_0.fetch_add(1, std::memory_order_acq_rel) != 0)
                violations.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::yield();
            active_on_0.fetch_sub(1, std::memory_order_acq_rel);
        }
    });
    /* Remapper thread repeatedly pausing card 0 (and {1, 0} in reverse order) for VMem unmaps. */
    std::thread remapper([&] {
        for (int it = 0; it < 100; ++it) {
            TpCardPause pause(it % 2 == 0 ? std::vector<int>{ 0 } : std::vector<int>{ 1, 0 });
            if (active_on_0.load(std::memory_order_acquire) != 0)
                violations.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::yield();
            if (active_on_0.load(std::memory_order_acquire) != 0)
                violations.fetch_add(1, std::memory_order_relaxed);
        }
    });

    remapper.join();
    stop.store(true, std::memory_order_relaxed);
    for (auto& w : workers) w.join();
    CHECK_EQ(violations.load(), 0);
}

/* 5. CardGate FIFO fairness: a continuous TP=2 step loop must not starve a TP=1 waiter on a
 *    shared card, and tp_gate_contended() must report waiting engines promptly. */
TEST(tp_step_lock_does_not_starve_tp1_readers) {
    TpGateActive g0({ 0 });
    TpGateActive g1({ 0, 1 });

    std::atomic<bool> stop{ false };
    std::atomic<bool> saw_contended{ false };
    std::atomic<int>  tp1_turns{ 0 };
    std::atomic<int>  tp2_turns{ 0 };

    std::thread tp2([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            TpStepLock lk({ 0, 1 }, /*acquire=*/true);
            tp2_turns.fetch_add(1, std::memory_order_relaxed);
            if (tp_gate_contended({ 0, 1 }))
                saw_contended.store(true, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    });

    /* Wait until TP=2 has started stepping, then run 30 TP=1 turns against it. */
    while (tp2_turns.load(std::memory_order_relaxed) < 2) std::this_thread::yield();

    std::thread tp1([&] {
        for (int i = 0; i < 30; ++i) {
            TpStepLock lk({ 0 }, /*acquire=*/true);
            tp1_turns.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    });

    tp1.join();
    stop.store(true, std::memory_order_relaxed);
    tp2.join();
    CHECK_EQ(tp1_turns.load(), 30);
    CHECK(saw_contended.load());
}

/* 6. CardGate FIFO fairness between two TP=1 engines on the same card: a continuous TP=1 loop
 *    must report tp_gate_contended({0}) when a peer TP=1 waits and never starve it. */
TEST(tp_step_lock_fair_between_two_tp1_engines) {
    TpGateActive g0({ 0 });
    TpGateActive g1({ 0 });

    std::atomic<bool> stop{ false };
    std::atomic<bool> saw_contended{ false };
    std::atomic<int>  a_turns{ 0 };
    std::atomic<int>  b_turns{ 0 };

    std::thread eng_a([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            TpStepLock lk({ 0 }, /*acquire=*/true);
            a_turns.fetch_add(1, std::memory_order_relaxed);
            if (tp_gate_contended({ 0 }))
                saw_contended.store(true, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    });

    while (a_turns.load(std::memory_order_relaxed) < 2) std::this_thread::yield();

    std::thread eng_b([&] {
        for (int i = 0; i < 30; ++i) {
            TpStepLock lk({ 0 }, /*acquire=*/true);
            b_turns.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    });

    eng_b.join();
    stop.store(true, std::memory_order_relaxed);
    eng_a.join();
    CHECK_EQ(b_turns.load(), 30);
    CHECK(saw_contended.load());
}

RAD_TEST_MAIN()
