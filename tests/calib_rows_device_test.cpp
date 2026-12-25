/* The calibration row sample's device copy (arch/common/rad_calib_rows.h) against the device
 * layer's own memory: the rows a reservoir keeps come back from a pitched activation buffer
 * whole and from the right place, an int8 input's rows come back as codes times scales, and the
 * kept set is the one the reservoir alone names. The reservoir (rad_row_reservoir.h) is read in
 * calib_rows_test.cpp, the whole tap against a Gram in engine_e2e_test.cpp. */
#include "rad_test.h"

#include "rad_device.h"
#include "../arch/common/rad_calib_rows.h"

#include <cstdlib>
#include <cstring>
#include <vector>

using rad::arch::CalibRows;
using rad::arch::RowReservoir;

namespace {

constexpr long long kCap = 20;

struct Setup {
    RadStream stream = nullptr;
    Setup() {
        ::setenv("RADIANCE_CALIB_ROWS", "20", 1);
        ::setenv("RADIANCE_CALIB_ROWS_SEED", "9", 1);
        REQUIRE_EQ(rad_dev_set(0), RAD_OK);
        REQUIRE_EQ(rad_stream_create(&stream, 0), RAD_OK);
    }
    ~Setup() { rad_stream_destroy(stream); }
};

/* A device buffer of `bytes` holding `src`. */
struct DevCopy {
    void* p = nullptr;
    DevCopy(RadStream s, const void* src, int64_t bytes) {
        p = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
        REQUIRE(p != nullptr);
        REQUIRE(rad_memcpy_async(p, src, bytes, s) >= 0);
        REQUIRE(rad_stream_sync(s) >= 0);
    }
    ~DevCopy() { rad_dev_free(p, RAD_MEM_DEVICE); }
};

}  /* namespace */

/* Rows of 24 columns in a buffer 40 wide (a column slice), offered in three batches. Each element
 * holds its row (high byte) and column (low byte), so a slot shows where its row came from. */
TEST(bf16_rows_come_back_whole_from_a_pitched_buffer) {
    Setup su;
    const int64_t k = 24, pitch = 40, first = 3, rows = 70;
    std::vector<uint16_t> src((size_t)((first + rows) * pitch), 0xffff);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t j = 0; j < k; ++j) src[(size_t)((first + r) * pitch + j)] = (uint16_t)((r << 8) | j);
    DevCopy dev(su.stream, src.data(), (int64_t)(src.size() * 2));

    CalibRows rows_tap;
    int64_t at = 0;
    for (int64_t n : { 7, 33, 30 }) {
        rows_tap.offer_bf16_at(su.stream, 0, 0, static_cast<const uint8_t*>(dev.p), first + at, n, k,
                               pitch);
        at += n;
    }
    REQUIRE(rows_tap.res.ready());
    CHECK(!rows_tap.failed);
    CHECK_EQ(rows_tap.res.seen(), rows);
    CHECK_EQ(rows_tap.res.stored(), (int64_t)kCap);

    /* the kept rows are the reservoir alone's choice, each whole and from its own place */
    RowReservoir alone;
    alone.init(k, kCap, rad::arch::RAD_ROWS_BF16, 9);
    std::vector<RowReservoir::Pick> picks;
    std::vector<int64_t> want((size_t)kCap, -1);
    int64_t base = 0;
    for (int64_t n : { 7, 33, 30 }) {
        alone.plan(n, &picks);
        for (const auto& p : picks) want[(size_t)p.slot] = base + p.row;
        base += n;
    }
    for (int64_t s = 0; s < kCap; ++s) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(rows_tap.res.slot(s));
        REQUIRE(row != nullptr);
        CHECK_EQ((int64_t)(row[0] >> 8), want[(size_t)s]);
        for (int64_t j = 0; j < k; ++j) CHECK_EQ((int)row[j], (int)((want[(size_t)s] << 8) | j));
    }
}

/* A column slice of a wider buffer (CalibFull's col0 with its col_pitch): the base moves by col0 elements. */
TEST(a_column_slice_of_a_wider_buffer_is_read_from_its_own_columns) {
    Setup su;
    const int64_t k = 16, pitch = 40, col0 = 9, rows = 30;
    std::vector<uint16_t> src((size_t)(rows * pitch), 0xffff);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t j = 0; j < pitch; ++j) src[(size_t)(r * pitch + j)] = (uint16_t)((r << 8) | j);
    DevCopy dev(su.stream, src.data(), (int64_t)(src.size() * 2));
    CalibRows tap;
    tap.offer_bf16_at(su.stream, 0, 0, static_cast<const uint8_t*>(dev.p) + col0 * 2, 0, rows, k, pitch);
    REQUIRE(tap.res.ready());
    for (int64_t s = 0; s < tap.res.stored(); ++s) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(tap.res.slot(s));
        for (int64_t j = 0; j < k; ++j) CHECK_EQ((int)(row[j] & 0xff), (int)(col0 + j));
    }
}

/* E4M3 codes (a routed expert's quantised input): rows come back as the decoded codes times their scales. */
TEST(fp8_rows_come_back_as_decoded_codes_times_scales) {
    Setup su;
    const int64_t k = 256, group = 128, ng = 2, n = 12;
    std::vector<uint8_t> q((size_t)(n * k));
    std::vector<float> sc((size_t)(n * ng));
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t j = 0; j < k; ++j) q[(size_t)(r * k + j)] = rad_f32_to_fp8e4m3((float)((r * 5 + j * 3) % 61) - 30.0f);
        for (int64_t g = 0; g < ng; ++g) sc[(size_t)(r * ng + g)] = 0.125f * (float)(r + 1 + g);
    }
    DevCopy dq(su.stream, q.data(), (int64_t)q.size());
    DevCopy ds(su.stream, sc.data(), (int64_t)(sc.size() * 4));
    CalibRows tap;
    tap.offer_q8_at(su.stream, 0, 0, static_cast<const int8_t*>(dq.p), static_cast<const uint8_t*>(ds.p), 0, n, k, group,
                    rad::arch::RowCodes::FP8E4M3);
    REQUIRE(tap.res.ready());
    CHECK_EQ(tap.res.stored(), n);
    for (int64_t r = 0; r < n; ++r) {
        const float* row = reinterpret_cast<const float*>(tap.res.slot(r));
        for (int64_t j = 0; j < k; ++j)
            CHECK_EQ(row[j], rad_fp8e4m3_to_f32(q[(size_t)(r * k + j)]) * sc[(size_t)(r * ng + j / group)]);
    }
}

/* The int8 form: codes q [n, 24] and scales [n, 3] (group 8) come back as q * s in f32. */
TEST(int8_rows_come_back_as_codes_times_scales) {
    Setup su;
    const int64_t k = 24, group = 8, ng = k / group, n = 30;
    std::vector<int8_t> q((size_t)(n * k));
    std::vector<float> sc((size_t)(n * ng));
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t j = 0; j < k; ++j) q[(size_t)(r * k + j)] = (int8_t)((r * 7 + j * 3) % 255 - 127);
        for (int64_t g = 0; g < ng; ++g) sc[(size_t)(r * ng + g)] = 0.25f * (float)(r + 1) + (float)g;
    }
    DevCopy dq(su.stream, q.data(), (int64_t)q.size());
    DevCopy ds(su.stream, sc.data(), (int64_t)(sc.size() * 4));

    CalibRows tap;
    tap.offer_q8_at(su.stream, 0, 0, static_cast<const int8_t*>(dq.p),
                    static_cast<const uint8_t*>(ds.p), 0, n, k, group, rad::arch::RowCodes::I8);
    REQUIRE(tap.res.ready());
    CHECK(!tap.failed);
    CHECK_EQ(tap.res.dtype(), rad::arch::RAD_ROWS_F32);
    CHECK_EQ(tap.res.stored(), (int64_t)kCap);
    for (int64_t s = 0; s < kCap; ++s) {
        const float* row = reinterpret_cast<const float*>(tap.res.slot(s));
        REQUIRE(row != nullptr);
        /* find the source row from the first column's value: scale (row + 1) / 4 times a code */
        bool found = false;
        for (int64_t r = 0; r < n && !found; ++r) {
            bool same = true;
            for (int64_t j = 0; j < k && same; ++j)
                same = row[j] == (float)q[(size_t)(r * k + j)] * sc[(size_t)(r * ng + j / group)];
            found = same;
        }
        CHECK(found);
    }
}

RAD_TEST_MAIN()
