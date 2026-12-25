/* r2d_w4nl.h -- libquant's `table=w4nl` codebook, read as an int8 level set.
 *
 * Shared by the RDNA2 MoE GEMM that multiplies these levels (r2d_moe_w4nl.hip) and the layout
 * hook that refuses a container the levels do not describe (r2d_w4nl_layout.cpp). It includes no
 * HIP header, so a host-only unit can use it.
 *
 * ================================================================== the codebook
 *
 * A w4nl64a8i8h expert is u4 codes indexing a sixteen-entry f32 table, one E4M3 scale per (row,
 * 64 of K) and one f32 second-level scale for the whole weight. The table is libquant's w4nl:
 * eight magnitudes ascending, then their negatives --
 *
 *     1.125  3.25  5.5  8  11  14  18  22   (and the same, negated)
 *
 * -- so a code's high bit is its sign and its low three bits index the magnitudes. Every level is
 * exact in E4M3 (three mantissa bits in one binade), which is why the scale below it can be an
 * E4M3 byte without the product losing anything.
 *
 * ================================================================== the level set
 *
 * RDNA2 has no fp8 arithmetic and no bf16 arithmetic: what it has is v_dot4_i32_i8, four exact
 * signed int8 multiply-accumulates a lane a cycle, and an f32 MAC. Four codes a cycle against one
 * is the whole reason this row exists, so the codebook is read as *the nearest of one int8 set*:
 *
 *     level(c)  ~=  kLevel[c] * kUnit          kUnit = 0.18965
 *     kLevel    =  6 17 29 42 58 74 95 116     (and their negatives)
 *
 * which is a rounding of table / kUnit to an integer under 128 (177 levels would need nine bits).
 * kUnit is the scale that minimises the squared level residual under the code histogram of
 * Qwen3.8-Next-Flash's GPTQ experts, the only container this table is written for: over the
 * 25,590 w4nl experts of models/qwen3.8-next-flash-iqr-v4.rad the optimum is 0.189649 by raw code
 * count and 0.189665 weighted by the scales squared, so libr4d's constant sits between them.
 *
 * What that costs is a *level* error, not a plumbing one: the reconstruction
 * kLevel[c] * kUnit * scale * scale2 differs from libref's table[c] * scale * scale2 by ~2.5e-3
 * relative L2, six hundred times f32's own resolution and six times E4M3's. It is not a rounding
 * of the f32 answer, it is a different weight, so nothing here may be called bit-exact and no
 * check may compare this row against libref's f32 codebook bit for bit. Every *index* is exact --
 * the code, its group, its level, the scale that covers it, and the number of times scale2 is
 * folded -- and `tests/r2d_moe_device_test.cpp` verifies both the exact int8-level arithmetic and
 * the bounded error against libref on the card.
 *
 * The dot does not need four codes a byte to be exact either way: an int8 product sum is an exact
 * integer in any order, so a group of 64 codes sums to the number libref's f32 chain approximates.
 *
 * ================================================================== the numbers around it
 *
 * kGroup is the scale group of the dtype (`w4nl64a8i8h`), pinned by abi/rad_planes.h's
 * rad_moe_cb_check against the encoding's own block, not a knob: a plane stored at another group
 * is refused by the hook rather than read at the wrong scale. kScale2 is the value the shipped
 * container states (libquant `scale2_value=0.0001220703125`); the row takes it from the container
 * rather than assuming it, and only checks it is a positive normal f32. It is a power of two, so
 * multiplying an E4M3 scale by it is exact -- the fold adds no rounding -- but it must be applied
 * exactly once: a weight that missed it would be 8192 times too large and one that applied it
 * twice 8192 times too small, silently in both directions.
 */
#ifndef R2D_W4NL_H
#define R2D_W4NL_H

#include "r2d_codecs.h"

#include <cstdint>

namespace r2d_w4nl {

/* The codebook's scale group: one E4M3 scale a 64 codes of K. */
static constexpr int kGroup = 64;
/* Codes in the table. */
static constexpr int kEntries = 16;

/* The container's table, libquant `table=w4nl`, as the joined `table` plane holds it: eight
 * magnitudes ascending, then their negatives. Compared bitwise against the plane at load. */
static constexpr float kTable[kEntries] = {
    1.125f, 3.25f, 5.5f, 8.0f, 11.0f, 14.0f, 18.0f, 22.0f,
    -1.125f, -3.25f, -5.5f, -8.0f, -11.0f, -14.0f, -18.0f, -22.0f,
};

/* The int8 set those levels are read as, and the unit that turns it back into the codebook. */
static constexpr int8_t kLevel[kEntries] = {
    6, 17, 29, 42, 58, 74, 95, 116,
    -6, -17, -29, -42, -58, -74, -95, -116,
};
static constexpr float kUnit = 0.18965f;

/* The shipped second-level scale, for the hook to compare against and for the report to quote.
 * The kernel never uses it: the value it folds is the container's. */
static constexpr float kScale2 = 0x1p-13f;

/* The set is a sign over the magnitudes and fits an int8; both hold by construction and a table
 * edited out of shape fails here rather than in the kernel. */
static_assert(kLevel[0] == -kLevel[8] && kLevel[1] == -kLevel[9] && kLevel[2] == -kLevel[10] &&
                  kLevel[3] == -kLevel[11] && kLevel[4] == -kLevel[12] &&
                  kLevel[5] == -kLevel[13] && kLevel[6] == -kLevel[14] &&
                  kLevel[7] == -kLevel[15],
              "w4nl's levels are magnitudes and their negatives");
static_assert(kLevel[7] < 127 && kLevel[0] > 0, "an int8 level set under 128");

/* ================================================================== the expansion
 *
 * A code dword holds eight u4 codes, element j in bits [4j, 4j+4) (rad_encoding.h: sub-byte
 * elements pack lowest first, so element 2i is the low nibble of byte i). Expanding four codes at
 * a time is one lookup a code, and the lookup is the only structure the arithmetic has.
 *
 * `levels_of_pair` is the definition -- two codes of one byte as two int8 levels, low code first,
 * in the low half of a dword -- and `pair_table` fills the 256-entry table a kernel stages in LDS
 * from it. `levels_of_dword` is the whole expansion of one code dword, through that table.
 */
R2D_HD uint32_t levels_of_pair(unsigned codes2) {
    return (uint32_t)(uint8_t)kLevel[codes2 & 0xFu] |
           ((uint32_t)(uint8_t)kLevel[(codes2 >> 4) & 0xFu] << 8);
}

R2D_HD void pair_table(uint32_t* pair) {
    for (int i = 0; i < 256; ++i) pair[i] = levels_of_pair((unsigned)i);
}

/* Eight codes of `codes8` as eight int8 levels: codes 0..3 in `*lo`, 4..7 in `*hi`, each dword
 * low code in the low byte so a v_dot4_i32_i8 against the activation's own dword pairs the two
 * up in ascending k. */
R2D_HD void levels_of_dword(const uint32_t* pair, uint32_t codes8, uint32_t* lo, uint32_t* hi) {
    *lo = pair[codes8 & 0xFFu] | (pair[(codes8 >> 8) & 0xFFu] << 16);
    *hi = pair[(codes8 >> 16) & 0xFFu] | (pair[(codes8 >> 24) & 0xFFu] << 16);
}

/* ================================================================== the guard
 *
 * Whether a container's `table` plane is the codebook the levels above describe. Checked on the
 * host when the weight is laid out (r2d_w4nl_layout.cpp) and again on the device before a block
 * computes, because the stored form carries the tag of a *layout*, not of a codebook: a blob
 * relaid out for another container, or reused from one, would pass every shape check and be
 * multiplied by the wrong sixteen numbers.
 */
R2D_HD bool table_matches(const float* tab) {
    if (!tab) return false;
    for (int i = 0; i < kEntries; ++i)
        if (r2d_bits_of(tab[i]) != r2d_bits_of(kTable[i])) return false;
    return true;
}

}  /* namespace r2d_w4nl */

#endif /* R2D_W4NL_H */
