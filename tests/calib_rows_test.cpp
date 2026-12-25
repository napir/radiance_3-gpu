/* The calibration row sample's host side (arch/common/rad_row_reservoir.h): which rows the
 * reservoir keeps, that the choice is repeatable and independent of how a stream is cut into
 * steps, and the RADROWS1 file. The device copy is read in calib_rows_device_test.cpp, the whole tap
 * against its Gram in engine_e2e_test.cpp. */
#include "rad_test.h"
#include "../arch/common/rad_row_reservoir.h"

#include <cstring>
#include <map>
#include <vector>

using rad::arch::RowReservoir;
using rad::arch::RAD_ROWS_F32;

namespace {

/* A stream of `n` rows whose single f32 value is the row's index, fed in batches of `batch`
 * (a list is cycled), into a reservoir of `cap` slots at `seed`. */
std::vector<float> run_stream(int64_t n, int64_t cap, uint64_t seed, const std::vector<int64_t>& batch) {
    RowReservoir r;
    r.init(1, cap, RAD_ROWS_F32, seed);
    std::vector<RowReservoir::Pick> picks;
    int64_t at = 0;
    for (size_t b = 0; at < n; ++b) {
        const int64_t m = std::min(batch[b % batch.size()], n - at);
        r.plan(m, &picks);
        for (const auto& p : picks) {
            const float v = (float)(at + p.row);
            std::memcpy(r.slot(p.slot), &v, 4);
        }
        at += m;
    }
    std::vector<float> out((size_t)r.stored());
    for (int64_t s = 0; s < r.stored(); ++s) std::memcpy(&out[(size_t)s], r.slot(s), 4);
    return out;
}

}  /* namespace */

TEST(a_stream_shorter_than_the_reservoir_is_kept_whole_in_order) {
    const std::vector<float> got = run_stream(37, 100, 5, { 8 });
    REQUIRE_EQ(got.size(), (size_t)37);
    for (size_t i = 0; i < got.size(); ++i) CHECK_EQ(got[i], (float)i);
}

TEST(a_longer_stream_keeps_exactly_cap_distinct_rows_of_the_stream) {
    const int64_t n = 5000, cap = 64;
    const std::vector<float> got = run_stream(n, cap, 1, { 33 });
    REQUIRE_EQ(got.size(), (size_t)cap);
    std::map<float, int> count;
    for (float v : got) {
        CHECK(v >= 0.0f && v < (float)n);
        ++count[v];
    }
    CHECK_EQ(count.size(), (size_t)cap);
}

/* Algorithm R keeps each row with probability cap / n, whatever its position: the mean number of
 * kept rows in each tenth of the stream, over many seeds, is cap / 10 (hypergeometric sd ~ 3 for
 * cap 100, so 200 seeds put the mean's sd at ~0.2; the bound is ~5 sd). */
TEST(the_sample_is_uniform_over_the_stream) {
    const int64_t n = 20000, cap = 100;
    const int seeds = 200;
    std::vector<double> tenth(10, 0.0);
    for (int s = 0; s < seeds; ++s)
        for (float v : run_stream(n, cap, (uint64_t)(1000 + s), { 97, 1, 500 }))
            tenth[(size_t)((int64_t)v * 10 / n)] += 1.0 / seeds;
    for (double m : tenth) CHECK(std::abs(m - (double)cap / 10.0) < 1.0);
}

TEST(the_sample_depends_on_the_seed_and_the_row_index_only) {
    const int64_t n = 12345, cap = 50;
    const std::vector<float> a = run_stream(n, cap, 7, { 64 });
    CHECK(a == run_stream(n, cap, 7, { 64 }));
    /* how the stream is cut into steps changes nothing: one row at a time, ragged, or all at once */
    CHECK(a == run_stream(n, cap, 7, { 1 }));
    CHECK(a == run_stream(n, cap, 7, { 3, 1000, 17, 2 }));
    CHECK(a == run_stream(n, cap, 7, { n }));
    CHECK(a != run_stream(n, cap, 8, { 64 }));
}

/* A batch far longer than the reservoir picks a slot twice now and then; the later row keeps it,
 * as one row at a time would, and no slot is listed twice. */
TEST(a_batch_names_each_slot_once) {
    RowReservoir r;
    r.init(1, 8, RAD_ROWS_F32, 3);
    std::vector<RowReservoir::Pick> picks;
    r.plan(8, &picks);
    r.plan(100000, &picks);
    std::map<int64_t, int> slots;
    int64_t prev = -1;
    for (const auto& p : picks) {
        ++slots[p.slot];
        CHECK(p.row > prev);
        prev = p.row;
    }
    for (const auto& kv : slots) CHECK_EQ(kv.second, 1);
    CHECK_EQ(r.seen(), (int64_t)100008);
}

/* The host-memory bound the header states: the store never holds more than cap * row_bytes, at any cap (a
 * vector's geometric growth alone overshoots it, 1.7x at cap 600). */
TEST(the_store_never_holds_more_than_the_cap) {
    for (int64_t cap : { 1, 7, 100, 600, 1000, 4096 }) {
        RowReservoir r;
        r.init(33, cap, RAD_ROWS_F32, 1);
        std::vector<RowReservoir::Pick> picks;
        r.plan(cap + 500, &picks);
        for (const auto& p : picks) REQUIRE(r.slot(p.slot) != nullptr);
        CHECK(r.capacity_bytes() <= (size_t)(cap * r.row_bytes()));
        CHECK_EQ(r.stored(), cap);
    }
    /* and a run shorter than the cap holds only what it saw */
    RowReservoir r;
    r.init(33, 100000, RAD_ROWS_F32, 1);
    std::vector<RowReservoir::Pick> picks;
    r.plan(10, &picks);
    for (const auto& p : picks) r.slot(p.slot);
    CHECK(r.capacity_bytes() < (size_t)(64 * r.row_bytes()));
}

TEST(a_row_file_round_trips) {
    radtest::TempDir d("calib_rows", false, true);
    REQUIRE(d.ok());
    const int64_t k = 6, n = 40, cap = 16;
    RowReservoir r;
    r.init(k, cap, RAD_ROWS_F32, 11);
    std::vector<RowReservoir::Pick> picks;
    r.plan(n, &picks);
    for (const auto& p : picks) {
        float row[6];
        for (int j = 0; j < 6; ++j) row[j] = (float)(p.row * 10 + j);
        std::memcpy(r.slot(p.slot), row, sizeof row);
    }
    REQUIRE(r.write(d.path.c_str(), "blk.3.ffn_gate_up", 2, 128));
    const std::string a = read_file(d / "rows.r2.blk.3.ffn_gate_up.bin");
    REQUIRE_EQ(a.size(), (size_t)(64 + cap * k * 4));
    CHECK(a.compare(0, 8, "RADROWS1") == 0);
    uint32_t u32[2];
    uint64_t u64[2];
    std::memcpy(u32, a.data() + 8, 8);
    CHECK_EQ(u32[0], 6u);
    CHECK_EQ(u32[1], 2u);
    std::memcpy(u64, a.data() + 16, 16);
    CHECK_EQ(u64[0], (uint64_t)cap);
    CHECK_EQ(u64[1], (uint64_t)n);
    std::memcpy(u32, a.data() + 32, 8);
    CHECK_EQ(u32[0], 128u);   /* domain */
    CHECK_EQ(u32[1], 2u);     /* f32 */
    std::memcpy(u64, a.data() + 40, 8);
    CHECK_EQ(u64[0], (uint64_t)11);
    /* every stored row is whole: its values count up from its own first */
    for (int64_t s = 0; s < cap; ++s) {
        float row[6];
        std::memcpy(row, a.data() + 64 + s * k * 4, sizeof row);
        for (int j = 1; j < 6; ++j) CHECK_EQ(row[j], row[0] + (float)j);
    }
    /* no staging file is left behind */
    CHECK(!std::filesystem::exists(d / "rows.r2.blk.3.ffn_gate_up.bin.tmp"));
}

RAD_TEST_MAIN()
