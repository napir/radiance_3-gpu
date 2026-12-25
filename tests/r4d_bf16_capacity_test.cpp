// Real AQL GEMM checks across registry, grid and 32-bit activation-offset boundaries.
// Sparse dyadic inputs have an exact independent four-term oracle, including split-K.
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_device.h"
#include "device/device.h"
#include "plugin/registry.h"
#include "rad_plugin.h"
#include "plugin_loader.h"
#include "rad_dev_buf.h"
#include <array>
#include <climits>
#include <cmath>

namespace {
inline RadTensor tensor(void* p, int64_t rows, int64_t cols) {
    return rad_tensor_2d(p, RAD_BF16, rows, cols);
}
float av(int64_t r, int j) {
    return (float)((r * (j + 1) + 3 * j) % 29 - 14) / 16;
}
float wv(int n, int j) {
    return (float)((n * (j + 2) + j) % 17 - 8) / 8;
}
void run(int M, int N, int K, const std::vector<std::array<int, 4>>& configs) {
    KernelPlugin lib;
    lib.open_named_or_throw("libr4d", false);
    RadStreamGuard s;
    const size_t abytes = (size_t)M * K * 2, ybytes = (size_t)M * N * 2;
    void* ap = rad_dev_alloc(abytes + 256, RAD_MEM_DEVICE);
    void* wp = rad_dev_alloc((size_t)N * K * 2, RAD_MEM_DEVICE);
    void* yp = rad_dev_alloc(ybytes + 256, RAD_MEM_DEVICE);
    REQUIRE(ap && wp && yp);
    std::vector<uint8_t> guard(128, 0x5a);
    for (auto pair : {std::pair<void*, size_t>{ap, abytes}, {yp, ybytes}}) {
        REQUIRE_EQ(rad_memcpy_async(pair.first, guard.data(), 128, s), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async((uint8_t*)pair.first + 128 + pair.second, guard.data(), 128, s),
                   RAD_OK);
    }
    const int indices[] = {0, 1, 32, K - 1};
    constexpr int block = 64;
    std::vector<uint16_t> a((size_t)block * K, 0), w((size_t)N * K, 0);
    for (int n = 0; n < N; ++n)
        for (int j = 0; j < 4; ++j)
            w[(size_t)n * K + indices[j]] = rad_f32_to_bf16(wv(n, j));
    REQUIRE_EQ(rad_memcpy_async(wp, w.data(), w.size() * 2, s), RAD_OK);
    for (int64_t r = 0; r < M; r += block) {
        int rows = (int)std::min<int64_t>(block, M - r);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < 4; ++j)
                a[(size_t)i * K + indices[j]] = rad_f32_to_bf16(av(r + i, j));
        REQUIRE_EQ(
            rad_memcpy_async((uint8_t*)ap + 128 + r * K * 2, a.data(), (size_t)rows * K * 2, s),
            RAD_OK);
        REQUIRE_EQ(rad_stream_sync(s),
                   RAD_OK); // keep the pageable staging buffer alive until consumed
    }
    std::vector<uint16_t> got((size_t)M * N), expected(got.size());
    for (int64_t r = 0; r < M; ++r)
        for (int n = 0; n < N; ++n) {
            float sum = 0;
            for (int j = 0; j < 4; ++j)
                sum += av(r, j) * wv(n, j);
            expected[(size_t)r * N + n] = rad_f32_to_bf16(sum);
        }
    RadTensor t[] = {tensor((uint8_t*)ap + 128, M, K), tensor(wp, N, K),
                     tensor((uint8_t*)yp + 128, M, N)};
    for (auto c : configs) {
        // c = tiled variant (0 for skinny), split count, row tiles, column waves.
        const auto* k = lib.row_or_throw(c[0] ? "gemm_bf16_nt_tiled" : "gemm_bf16_nt_m64");
        RadParam p[] = {RAD_INT("sk", c[1]), RAD_INT("mb", c[2]), RAD_INT("wv", c[3]),
                        RAD_INT("tile", c[0])};
        RadArgs args{};
        args.t = t;
        args.n_t = 3;
        args.p = p;
        args.n_p = 4;
        REQUIRE_EQ(k->launch(&args, s), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(s), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(got.data(), t[2].data, ybytes, s), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(s), RAD_OK);
        size_t bad = 0;
        while (bad < got.size() && got[bad] == expected[bad])
            ++bad;
        fprintf(stderr, "    %s M=%d N=%d K=%d tile=%d sk=%d mb=%d wv=%d first_mismatch=%zu/%zu\n",
                k->name, M, N, K, c[0], c[1], c[2], c[3], bad, got.size());
        CHECK_EQ(bad, got.size());
        for (auto pair : {std::pair<void*, size_t>{ap, abytes}, {yp, ybytes}}) {
            std::vector<uint8_t> before(128), after(128);
            REQUIRE_EQ(rad_memcpy_async(before.data(), pair.first, 128, s), RAD_OK);
            REQUIRE_EQ(
                rad_memcpy_async(after.data(), (uint8_t*)pair.first + 128 + pair.second, 128, s),
                RAD_OK);
            REQUIRE_EQ(rad_stream_sync(s), RAD_OK);
            CHECK(before == guard);
            CHECK(after == guard);
        }
    }
    rad_dev_free(ap, RAD_MEM_DEVICE);
    rad_dev_free(wp, RAD_MEM_DEVICE);
    rad_dev_free(yp, RAD_MEM_DEVICE);
}
}
TEST(bf16_capacity_preserves_existing_kernel_selection) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    rad::Registry r;
    REQUIRE_EQ(r.load_dir(home() + "/kernels", {"libr4d", "libref"}), RAD_OK);
    // Nomic/Qwen projection widths, a narrow output, and a vision-style K tail. Enlarging
    // the row range must preserve the old small/prefill ladder, including its seam values.
    struct Case { int m, n, k; const char* name; };
    const Case cases[] = {
        {1, 2304, 768, "gemm_bf16_nt_m16"},
        {16, 3584, 1024, "gemm_bf16_nt_m16"},
        {17, 3584, 1024, "gemm_bf16_nt_m64"},
        {64, 2304, 768, "gemm_bf16_nt_m64"},
        {65, 2304, 768, "gemm_bf16_nt_tiled"},
        {511, 768, 3072, "gemm_bf16_nt_tiled"},
        {65536, 1024, 3584, "gemm_bf16_nt_tiled"},
        {65, 17, 768, "gemm_bf16_nt_m64"},
        {65, 768, 1040, "gemm_bf16_nt_m64"},
    };
    for (const auto& c : cases) {
        rad::Geometry g;
        g.set_i("M", c.m);
        g.set_i("N", c.n);
        g.set_i("K", c.k);
        g.set_s("dtype", "bf16");
        const auto* row = r.select("gemm_nt", g, RAD_DOMAIN_DEVICE);
        REQUIRE(row);
        CHECK_EQ(std::string(row->info->name), c.name);
    }
}
TEST(bf16_capacity_old_boundary_and_ragged_tails) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    for (int m : {65536, 65537, 131073})
        run(m, 129, 64, {{0, 1, 1, 1}, {0, 4, 3, 2}, {1, 1, 1, 1}, {2, 4, 1, 1}});
}
TEST(bf16_capacity_grid_row_rebase) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    run(65535 * 16 + 1, 17, 64, {{0, 1, 1, 1}});
}
TEST(bf16_capacity_unsigned_activation_offset_rebase) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    // >2^32 BF16 elements (~8 GiB). Host staging stays bounded at 8 MiB.
    run(65539, 129, 65536, {{0, 4, 1, 1}, {1, 4, 1, 1}, {2, 1, 1, 1}});
}
TEST(bf16_capacity_preserves_chained_decode_dependencies) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    KernelPlugin lib;
    lib.open_named_or_throw("libr4d", false);
    const auto* k = lib.row_or_throw("gemm_bf16_nt_m64");
    constexpr int m = 17, n = 64;
    std::vector<uint16_t> x(m * n), w(n * n, 0), got(m * n);
    for (int i = 0; i < m * n; ++i)
        x[i] = rad_f32_to_bf16((float)(i % 23 - 11) / 16);
    for (int i = 0; i < n; ++i)
        w[i * n + i] = rad_f32_to_bf16(2.f);
    void* xp = rad_dev_alloc(x.size() * 2, RAD_MEM_DEVICE);
    void* wp = rad_dev_alloc(w.size() * 2, RAD_MEM_DEVICE);
    void* yp = rad_dev_alloc(x.size() * 2, RAD_MEM_DEVICE);
    void* zp = rad_dev_alloc(x.size() * 2, RAD_MEM_DEVICE);
    REQUIRE(xp && wp && yp && zp);
    RadStreamGuard stream;
    REQUIRE_EQ(rad_memcpy_async(xp, x.data(), x.size() * 2, stream), RAD_OK);
    REQUIRE_EQ(rad_memcpy_async(wp, w.data(), w.size() * 2, stream), RAD_OK);
    RadParam p[] = {RAD_INT("chain", 1), RAD_INT("mb", 1), RAD_INT("sk", 4), RAD_INT("wv", 1)};
    RadTensor first[] = {tensor(xp, m, n), tensor(wp, n, n), tensor(yp, m, n)};
    RadTensor second[] = {tensor(yp, m, n), tensor(wp, n, n), tensor(zp, m, n)};
    RadArgs a{};
    a.n_t = 3;
    a.p = p;
    a.n_p = 4;
    rad_dev_chain_infer(1);
    REQUIRE_EQ(rad_dev_chain_enabled(), 1);
    for (int repeat = 0; repeat < 8; ++repeat) {
        a.t = first;
        REQUIRE_EQ(k->launch(&a, stream), RAD_OK);
        a.t = second;
        REQUIRE_EQ(k->launch(&a, stream), RAD_OK);
    }
    REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);
    rad_dev_chain_infer(0);
    REQUIRE_EQ(rad_memcpy_async(got.data(), zp, got.size() * 2, stream), RAD_OK);
    REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);
    for (size_t i = 0; i < got.size(); ++i)
        CHECK_EQ(got[i], rad_f32_to_bf16(4 * rad_bf16_to_f32(x[i])));
    for (void* v : {xp, wp, yp, zp})
        rad_dev_free(v, RAD_MEM_DEVICE);
}
TEST(bf16_capacity_invalid_and_multilaunch_chain_fail_before_issue) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    KernelPlugin lib;
    lib.open_named_or_throw("libr4d", false);
    RadTensor t[] = {tensor((void*)0x1000, 65539, 65536), tensor((void*)0x2000, 129, 65536),
                     tensor((void*)0x3000, 65539, 129)};
    RadParam p[] = {RAD_INT("chain", 1), RAD_INT("mb", 1), RAD_INT("sk", 1), RAD_INT("wv", 1)};
    RadArgs a{};
    a.t = t;
    a.n_t = 3;
    a.p = p;
    a.n_p = 4;
    CHECK_EQ(lib.row_or_throw("gemm_bf16_nt_m64")->launch(&a, nullptr), RAD_E_UNSUPPORTED);
    p[0].ival = 0;
    t[0].shape[0] = t[2].shape[0] = (int64_t)INT_MAX + 1;
    CHECK_EQ(lib.row_or_throw("gemm_bf16_nt_m64")->launch(&a, nullptr), RAD_E_SHAPE);
    CHECK_EQ(lib.row_or_throw("gemm_bf16_nt_tiled")->launch(&a, nullptr), RAD_E_SHAPE);
    t[0] = tensor((void*)0x1000, 65, 65536);
    t[2] = tensor((void*)0x3000, 65, 65536);
    CHECK_EQ(lib.row_or_throw("gemm_bf16_nt_m64")->launch(&a, nullptr), RAD_E_SHAPE); // W span exceeds u32
    CHECK_EQ(lib.row_or_throw("gemm_bf16_nt_tiled")->launch(&a, nullptr), RAD_E_SHAPE);
}
/* DeepSeek V4.1 issues its index key projection over the rows that hold work, so the launch's row
 * count follows the step. A row's bytes must not follow it: at every band (m16 to 16 rows, m64 to
 * 64, tiled above) the rows are held to the tiled row's launch over the whole matrix, at dense
 * inputs whose sums round. The shapes are that projection (128 x 512 over 12K rows) and the
 * ratio-1 compressor's (512 x 5120). The last launch names another split count and must differ:
 * equal bytes above are then the kernels' order, not sums that happen to be exact. */
TEST(bf16_gemm_rows_keep_their_bytes_at_every_row_count_and_in_every_band) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    KernelPlugin lib;
    lib.open_named_or_throw("libr4d", false);
    RadStreamGuard s;
    struct Shape { int M, N, K; };
    for (const Shape sh : {Shape{12296, 128, 512}, Shape{2100, 512, 5120}}) {
        const int M = sh.M, N = sh.N, K = sh.K;
        std::vector<uint16_t> a((size_t)M * K), w((size_t)N * K);
        uint32_t seed = 0x9e3779b9u ^ (uint32_t)(N * 131 + K);
        const auto val = [&seed] {
            seed = seed * 1664525u + 1013904223u;
            const uint32_t r = seed >> 8;
            const float v = std::ldexp(1.0f + (float)(r & 0xffff) / 65536.0f, (int)((r >> 16) % 10) - 6);
            return rad_f32_to_bf16((r >> 23) & 1 ? -v : v);
        };
        for (auto& v : a) v = val();
        for (auto& v : w) v = val();
        void* ap = rad_dev_alloc(a.size() * 2, RAD_MEM_DEVICE);
        void* wp = rad_dev_alloc(w.size() * 2, RAD_MEM_DEVICE);
        void* yp = rad_dev_alloc((size_t)M * N * 2, RAD_MEM_DEVICE);
        REQUIRE(ap && wp && yp);
        REQUIRE_EQ(rad_memcpy_async(ap, a.data(), a.size() * 2, s), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(wp, w.data(), w.size() * 2, s), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(s), RAD_OK);
        std::vector<uint16_t> ref((size_t)M * N), got(ref.size());
        const std::vector<uint16_t> poison(ref.size(), 0x7fc1);
        /* One launch of `row` over the first m rows into a poisoned plane; `sk` 0 is the row's own split. */
        const auto launch = [&](const char* row, int m, int sk, std::vector<uint16_t>& out) {
            RadTensor t[] = {tensor(ap, m, K), tensor(wp, N, K), tensor(yp, m, N)};
            RadParam p[] = {RAD_INT("sk", sk)};
            RadArgs args{};
            args.t = t;
            args.n_t = 3;
            args.p = p;
            args.n_p = 1;
            if (rad_memcpy_async(yp, poison.data(), (size_t)m * N * 2, s) != RAD_OK) return false;
            if (lib.row_or_throw(row)->launch(&args, s) != RAD_OK) return false;
            if (rad_memcpy_async(out.data(), yp, (size_t)m * N * 2, s) != RAD_OK) return false;
            return rad_stream_sync(s) == RAD_OK;
        };
        const auto differing = [&](int m) {
            size_t bad = 0;
            for (size_t i = 0; i < (size_t)m * N; ++i) bad += got[i] != ref[i];
            return bad;
        };
        REQUIRE(launch("gemm_bf16_nt_tiled", M, 0, ref));
        CHECK(ref != poison);
        for (const int m : {1, 2, 3, 15, 16, 17, 33, 64, 65, 129, 1537}) {
            const char* row = m <= 16   ? "gemm_bf16_nt_m16"
                              : m <= 64 ? "gemm_bf16_nt_m64"
                                        : "gemm_bf16_nt_tiled";
            REQUIRE(launch(row, m, 0, got));
            const size_t bad = differing(m);
            fprintf(stderr, "    %s M=%d of %d N=%d K=%d differing=%zu/%zu\n", row, m, M, N, K, bad,
                    (size_t)m * N);
            CHECK_EQ(bad, (size_t)0);
        }
        REQUIRE(launch("gemm_bf16_nt_m64", 64, 1, got));
        const size_t moved = differing(64);
        fprintf(stderr, "    gemm_bf16_nt_m64 M=64 N=%d K=%d sk=1 differing=%zu/%zu\n", N, K, moved,
                (size_t)64 * N);
        CHECK(moved > 0);
        rad_dev_free(ap, RAD_MEM_DEVICE);
        rad_dev_free(wp, RAD_MEM_DEVICE);
        rad_dev_free(yp, RAD_MEM_DEVICE);
    }
}
RAD_TEST_MAIN()
