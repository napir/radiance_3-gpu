/* ggml_dequant_test.cpp -- libquant's dequantize_row_<type> (lq_ggml_dequant.h) against llama.cpp.
 *
 * Every type dequant_of serves decodes the same deterministic blocks (random bytes, the f16
 * scale fields forced to finite, moderate values) to a pinned FNV-1a of the f32 bytes. Each pin was
 * confirmed equal to llama.cpp's own ggml_get_type_traits(type)->to_float on the same bytes, built
 * at 3a4d30417, so a pin that moves is a value that is no longer llama.cpp's. Each row spans
 * several blocks, so a block's state leaking into the next shows too.
 */
#include "rad_test.h"
#include "../libquant/lq_ggml_dequant.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

enum Fix { F16, F16_F16, IQ1M };

struct Type {
    const char* name;
    uint32_t    type;       /* ggml.h's number */
    int64_t     block;      /* values one block covers */
    size_t      bytes;      /* bytes one block occupies */
    Fix         fix;
    size_t      at0, at1;   /* where the f16 fields sit in a block */
    uint64_t    fnv;        /* of the f32 bytes of NB blocks */
};

const int NB = 5;

const Type kTypes[] = {
    { "q4_0",    2,  32, 18,  F16,     0,   0, 0xad000733bf4aca9bull },
    { "q4_1",    3,  32, 20,  F16_F16, 0,   2, 0x062766d1bae3c6e6ull },
    { "q5_0",    6,  32, 22,  F16,     0,   0, 0x692352294248ed6aull },
    { "q5_1",    7,  32, 24,  F16_F16, 0,   2, 0x739a48e0153d4cc3ull },
    { "q8_0",    8,  32, 34,  F16,     0,   0, 0x0146db54011dcb9cull },
    { "q2_K",    10, 256, 84, F16_F16, 80,  82, 0x5e1aa5ea6e422ed8ull },
    { "q3_K",    11, 256, 110, F16,    108, 0, 0x623db4ce2c809656ull },
    { "q4_K",    12, 256, 144, F16_F16, 0,  2, 0x1e34158da58245dbull },
    { "q5_K",    13, 256, 176, F16_F16, 0,  2, 0x942c39555dc9a708ull },
    { "q6_K",    14, 256, 210, F16,    208, 0, 0x1287dce3f7603e25ull },
    { "iq2_xxs", 16, 256, 66, F16,     0,   0, 0x25c7af0bd939005dull },
    { "iq2_xs",  17, 256, 74, F16,     0,   0, 0xa915faea2974a204ull },
    { "iq3_xxs", 18, 256, 98, F16,     0,   0, 0xb5bb4737bd3226a2ull },
    { "iq1_s",   19, 256, 50, F16,     0,   0, 0xfd051b4df17365a3ull },
    { "iq4_nl",  20, 32, 18,  F16,     0,   0, 0x62254e6390aea0ffull },
    { "iq3_s",   21, 256, 110, F16,    0,   0, 0x3e472cc0d9eb3249ull },
    { "iq2_s",   22, 256, 82, F16,     0,   0, 0x4c3d4b0e32b6557cull },
    { "iq4_xs",  23, 256, 136, F16,    0,   0, 0x4cc985ba7f14b915ull },
    { "iq1_m",   29, 256, 56, IQ1M,    0,   0, 0xe6528fad18fe5368ull },
};

uint64_t seed = 0xD1B54A32D192ED03ull;
uint64_t rnd() { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed >> 33; }

/* a finite f16 with a moderate exponent, so no product leaves f32's range */
uint16_t f16_bits() { return (uint16_t)((rnd() & 0x8000u) | ((5u + rnd() % 14u) << 10) | (rnd() & 0x3FFu)); }

/* NB blocks of one type: random bytes, then the scale fields set */
std::vector<uint8_t> blocks_of(const Type& t) {
    std::vector<uint8_t> b((size_t)NB * t.bytes);
    for (uint8_t& c : b) c = (uint8_t)rnd();
    for (int i = 0; i < NB; ++i) {
        uint8_t* p = b.data() + (size_t)i * t.bytes;
        uint16_t h;
        switch (t.fix) {
        case F16_F16:
            h = f16_bits(); std::memcpy(p + t.at0, &h, 2);
            h = f16_bits(); std::memcpy(p + t.at1, &h, 2);
            break;
        case F16:
            h = f16_bits(); std::memcpy(p + t.at0, &h, 2);
            break;
        case IQ1M:   /* the f16 scale is spread over the top nibble of the four u16 scales */
            h = f16_bits();
            for (int j = 0; j < 4; ++j) {
                uint8_t* s = p + 48 + 2 * j + 1;     /* high byte of scales[j] */
                *s = (uint8_t)((*s & 0x0F) | (((h >> (4 * j)) & 0xF) << 4));
            }
            break;
        }
    }
    return b;
}

uint64_t fnv1a(const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 0x100000001b3ull; }
    return h;
}

}  /* namespace */

TEST(dequant_of_equals_llama_cpps_to_float) {
    for (const Type& t : kTypes) {
        seed = 0xD1B54A32D192ED03ull ^ t.type;
        const lq::ggml::DequantFn dq = lq::ggml::dequant_of(t.type);
        REQUIRE(dq != nullptr);
        const std::vector<uint8_t> b = blocks_of(t);
        std::vector<float> y((size_t)NB * (size_t)t.block);
        dq(b.data(), y.data(), (int64_t)y.size());
        bool finite = true;
        for (float f : y) finite = finite && f == f && f - f == 0.0f;
        CHECK(finite);
        const uint64_t h = fnv1a(y.data(), y.size() * sizeof(float));
        if (h != t.fnv)
            std::fprintf(stderr, "    %s: fnv 0x%016llx, pinned 0x%016llx\n", t.name,
                         (unsigned long long)h, (unsigned long long)t.fnv);
        CHECK(h == t.fnv);
    }
}

TEST(a_type_without_a_dequantiser_is_null) {
    CHECK(lq::ggml::dequant_of(0) == nullptr);     /* f32 */
    CHECK(lq::ggml::dequant_of(1) == nullptr);     /* f16 */
    CHECK(lq::ggml::dequant_of(30) == nullptr);    /* bf16 */
}

RAD_TEST_MAIN()
