/* philox_dist_test -- CPU-side distribution check of abi/rad_philox.h's normal stream.
 * The er_sde golden parity test uses radiance's own noise on both sides, so it can never see a
 * wrong distribution; this checks the stream itself: mean, variance, skew, kurtosis, the
 * cos/sin pairing correlation, and lag-1 autocorrelation over several seeds. A header-only
 * check, so it lives in the standalone suite: zero rad_core link, on the 10 s CPU budget. */
#include "rad_test.h"
#include "rad_philox.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

const size_t kN = 1u << 22; /* 4.2M elements per seed */

struct Stats {
    double mean, var, skew, kurt, pair_corr, lag1;
};

Stats stream_stats(uint64_t seed) {
    std::vector<float> x(kN);
    for (size_t i = 0; i < kN; ++i) x[i] = rad_philox_normal(seed, i);
    double s1 = 0, s2 = 0, s3 = 0, s4 = 0;
    for (size_t i = 0; i < kN; ++i) {
        s1 += x[i]; s2 += (double)x[i] * x[i];
        s3 += (double)x[i] * x[i] * x[i]; s4 += (double)x[i] * x[i] * x[i] * x[i];
    }
    Stats st;
    st.mean = s1 / kN; st.var = s2 / kN - st.mean * st.mean;
    st.skew = (s3 / kN - 3 * st.mean * s2 / kN + 2 * st.mean * st.mean * st.mean) / std::pow(st.var, 1.5);
    st.kurt = (s4 / kN - 4 * st.mean * s3 / kN + 6 * st.mean * st.mean * s2 / kN
               - 3 * st.mean * st.mean * st.mean * st.mean) / (st.var * st.var);
    /* Pairing correlation: element 4g vs 4g+1, the first of the two cos/sin pairs a group of
     * four carries (rad_philox_normal puts cos on an even j and sin on the odd one), plus lag-1
     * over the whole stream. The statistic correlates genuinely adjacent draws; it does not
     * check every pair of a group. */
    double pc = 0, lag1 = 0, m1 = 0, m2 = 0;
    for (size_t g = 0; g + 1 < kN; g += 2) pc += (double)x[g] * x[g + 1];
    pc /= (kN / 2);
    for (size_t i = 0; i + 1 < kN; ++i) { lag1 += (double)x[i] * x[i + 1]; m1 += x[i]; m2 += x[i + 1]; }
    st.pair_corr = pc;
    st.lag1 = lag1 / (kN - 1) - (m1 / (kN - 1)) * (m2 / (kN - 1));
    return st;
}

/* One seed's stream against the gate. The variance is in the gate too: it is the statistic that
 * catches a Box-Muller scaled by the wrong constant, which skew and kurtosis would not. */
void check_seed(uint64_t seed) {
    Stats st = stream_stats(seed);
    CHECK_NEAR(st.mean, 0.0, 0.01);
    CHECK_NEAR(st.var, 1.0, 0.01);
    CHECK_NEAR(st.skew, 0.0, 0.05);
    CHECK_NEAR(st.kurt, 3.0, 0.1);
    CHECK_NEAR(st.pair_corr, 0.0, 0.01);
    CHECK_NEAR(st.lag1, 0.0, 0.01);
}

}  /* namespace */

TEST(philox_normal_seed_20261217) { check_seed(20261217u); }
TEST(philox_normal_seed_deadbeefcafe) { check_seed(0xDEADBEEFCAFEULL); }
TEST(philox_normal_seed_one) { check_seed(1ULL); }
TEST(philox_normal_seed_all_ones) { check_seed(0xFFFFFFFFFFFFFFFFULL); }