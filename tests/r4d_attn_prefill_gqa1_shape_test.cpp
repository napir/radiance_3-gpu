/* r4d_attn_prefill_gqa1_shape_test.cpp -- the h256 gqa1 prefill row's declare, proven against
 * the bench's own shape.
 *
 * --bench's dense prefill bars call the row directly (libr4d/r4d_selftest.cpp,
 * dense_prefill_bench) at q_len 2048, 16 query heads, 16 KV heads (gqa 1), head_dim 256,
 * paged block 16, bf16 cache, over the histories 8k/32k/64k. The row's declare
 * (r4d_shape_attn_paged, libr4d/r4d_shapes.cpp) is what a tool needs to size buffers; a
 * geometry the declare declines is skipped by tools, not launched. This test builds the
 * bench's exact parameters for each history and checks that the declare accepts them and
 * describes exactly the tensors the bench allocates:
 *
 *   q    bf16 [2048, 16, 256]
 *   kv   bf16 [pages, 16, 16, 512]   pages = ceil(history / 16)
 *   bt   i32  [1, pages]
 *   su   i32  [1], const history
 *   out  bf16 [2048, 16, 256]
 *
 * and that k_descale, v_descale and cu_seqlens are absent. The parameters mirror the bench,
 * including causal and window, which the declare ignores: the declare is checked against the
 * geometry the bench really passes, not a simplified one.
 */
#include "rad_test.h"

#include "r4d_plugin.h"

#include <cstddef>
#include <cstring>

namespace {

static const int kQueryLen = 2048;
static const int kHeadDim = 256;
static const int kGqa = 1;
static const int kBlockSize = 16;
static const int kHeads = 16;
static const int kHistories[] = { 8192, 32768, 65536 };

/* The bench's own parameters, mirrored key for key (libr4d/r4d_selftest.cpp,
 * dense_prefill_bench). n_head and ctx describe the cache depth, which the launch derives from
 * the block table but the declare must be told. */
static int bench_params(int history, RadParam* p, int max) {
    int n = 0;
    auto set_i = [&](const char* k, long long v) {
        p[n].key = k; p[n].kind = RAD_P_INT; p[n].ival = v; p[n].ihi = 0;
        p[n].sval = nullptr; p[n].dval = 0.0; ++n;
    };
    auto set_s = [&](const char* k, const char* v) {
        p[n].key = k; p[n].kind = RAD_P_STR; p[n].ival = 0; p[n].ihi = 0;
        p[n].sval = v; p[n].dval = 0.0; ++n;
    };
    set_i("q_len", kQueryLen);
    set_i("head_dim", kHeadDim);
    set_i("gqa", kGqa);
    set_i("block_size", kBlockSize);
    set_i("causal", 1);
    set_i("window", 0);
    set_i("n_head", kHeads);
    set_i("ctx", history);
    set_s("q_dtype", "bf16");
    set_s("kv_dtype", "bf16");
    return n < max ? n : max;
}

TEST(the_h256_gqa1_row_declare_accepts_the_bench_shape) {
    for (int history : kHistories) {
        const int pages = (history + kBlockSize - 1) / kBlockSize;
        RadParam p[10];
        const int n = bench_params(history, p, 10);
        REQUIRE_EQ(n, 10);
        for (int op = 0; op < 8; ++op) {
            RadOpdDesc d{};
            REQUIRE_EQ(r4d_shape_attn_paged(p, n, op, &d), RAD_OK);
            if (op == 4 || op == 5 || op == 6) CHECK(d.flags & RAD_OPD_F_ABSENT);
        }
        /* q and out: [q_len, heads, head_dim], bf16 */
        for (int op : { 0, 7 }) {
            RadOpdDesc d{};
            REQUIRE_EQ(r4d_shape_attn_paged(p, n, op, &d), RAD_OK);
            CHECK_EQ(d.dtype, RAD_BF16);
            CHECK_EQ(d.rank, 3u);
            CHECK_EQ(d.shape[0], kQueryLen);
            CHECK_EQ(d.shape[1], kHeads);
            CHECK_EQ(d.shape[2], kHeadDim);
        }
        /* kv: [pages, kvh, bs, 2 * head_dim], bf16 */
        {
            RadOpdDesc d{};
            REQUIRE_EQ(r4d_shape_attn_paged(p, n, 1, &d), RAD_OK);
            CHECK_EQ(d.dtype, RAD_BF16);
            CHECK_EQ(d.rank, 4u);
            CHECK_EQ(d.shape[0], pages);
            CHECK_EQ(d.shape[1], kHeads);  /* gqa 1: one q head per kv head */
            CHECK_EQ(d.shape[2], kBlockSize);
            CHECK_EQ(d.shape[3], 2 * kHeadDim);
        }
        /* block table: i32 [1, pages], each entry an index into the page range */
        {
            RadOpdDesc d{};
            REQUIRE_EQ(r4d_shape_attn_paged(p, n, 2, &d), RAD_OK);
            CHECK_EQ(d.dtype, RAD_I32);
            CHECK_EQ(d.rank, 2u);
            CHECK_EQ(d.shape[0], 1);
            CHECK_EQ(d.shape[1], pages);
            CHECK_EQ(d.idx_max, pages);
        }
        /* seqused: i32 [1], the context length, not a draw */
        {
            RadOpdDesc d{};
            REQUIRE_EQ(r4d_shape_attn_paged(p, n, 3, &d), RAD_OK);
            CHECK_EQ(d.dtype, RAD_I32);
            CHECK_EQ(d.rank, 1u);
            CHECK_EQ(d.shape[0], 1);
            CHECK_EQ(d.idx_const, history);
        }
    }
}

TEST(the_h256_gqa1_row_declare_declines_a_missing_head_count) {
    /* The bench passes n_head to the declare because the kernel derives the head count from
     * the q tensor while the declare cannot see tensors: without it the declare declines
     * rather than size a buffer with a guessed head count. A caller without n_head gets the
     * skip, not a plausible-looking shape. */
    RadParam p[8];
    std::size_t i = 0;
    auto set_i = [&](const char* k, long long v) {
        p[i].key = k; p[i].kind = RAD_P_INT; p[i].ival = v; p[i].ihi = 0;
        p[i].sval = nullptr; p[i].dval = 0.0; ++i;
    };
    auto set_s = [&](const char* k, const char* v) {
        p[i].key = k; p[i].kind = RAD_P_STR; p[i].ival = 0; p[i].ihi = 0;
        p[i].sval = v; p[i].dval = 0.0; ++i;
    };
    set_i("q_len", kQueryLen);
    set_i("head_dim", kHeadDim);
    set_i("gqa", kGqa);
    set_i("block_size", kBlockSize);
    set_i("ctx", 8192);
    set_s("q_dtype", "bf16");
    set_s("kv_dtype", "bf16");
    RadOpdDesc d{};
    CHECK_EQ(r4d_shape_attn_paged(p, (int)i, 0, &d), RAD_E_UNSUPPORTED);
}

}  /* namespace */

RAD_TEST_MAIN()
