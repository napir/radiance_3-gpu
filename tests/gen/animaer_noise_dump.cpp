/* animaer_noise_dump -- standalone helper for the anima er_sde / euler_ancestral parity test.
 *
 * Prints the exact Philox normal stream the flow_sampler kernel draws its noise from, so the
 * Python golden generator (tests/gen/mkanimaer_golden.py) can drive ComfyUI's sample_er_sde /
 * sample_euler_ancestral_RF with byte-identical noise and compare update rules term for term.
 *
 * The kernel draws, for entry 0 at step `stp` and element (k, c):
 *     rad_philox_normal_s(sd, 1 + stp, k * n + c)      with  sd = seed[0] | seed[1] << 32
 * exactly as libref/ref_gen.cpp's ref_flow_sampler does, so this dumps that expression and
 * nothing else. It links nothing but abi/rad_philox.h (header-only) and compiles with plain g++:
 *     g++ -O2 -I <repo>/abi tests/gen/animaer_noise_dump.cpp -o animaer_noise_dump
 *
 * Usage: animaer_noise_dump <seed_lo> <seed_hi> <n> <len> <steps>
 * Output: one f32 per line, %.9g (nine significant digits round-trip an f32 exactly), in
 * step-major order -- step 0's n*len elements, then step 1's, and so on.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "rad_philox.h"

int main(int argc, char** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s <seed_lo> <seed_hi> <n> <len> <steps>\n", argv[0]);
        return 2;
    }
    const uint64_t sd = ((uint64_t)strtoul(argv[1], nullptr, 0)) |
                        (((uint64_t)strtoul(argv[2], nullptr, 0)) << 32);
    const int64_t n     = strtoll(argv[3], nullptr, 0);
    const int64_t len   = strtoll(argv[4], nullptr, 0);
    const int64_t steps = strtoll(argv[5], nullptr, 0);
    if (n <= 0 || len <= 0 || steps <= 0) {
        fprintf(stderr, "n, len and steps must be positive\n");
        return 2;
    }
    for (int64_t st = 0; st < steps; ++st) {
        for (int64_t k = 0; k < len; ++k) {
            for (int64_t c = 0; c < n; ++c) {
                const float v = rad_philox_normal_s(sd, (uint64_t)(1 + st), (uint64_t)(k * n + c));
                printf("%.9g\n", (double)v);
            }
        }
    }
    return 0;
}