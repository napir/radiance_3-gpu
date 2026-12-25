// Independent operation checks on the engine's actual AQL queue, against libref. Ordinary host
// CTest skips these; the explicit card entry is the hardware gate. No model weights required.
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_device.h"
#include "rad_plugin.h"
#include "plugin_loader.h"
#include "rad_dev_buf.h"
#include <memory>
#include <random>

namespace {
const RadKernelInfo* find_op_opt(const KernelPlugin& plug, const char* op, int dim) {
    return plug.find_if([op, dim](const RadKernelInfo* k) {
        if (!k->op || std::strcmp(k->op, op)) return false;
        for (int j = 0; j < k->n_constraints; ++j) {
            auto& c = k->constraints[j];
            if (!std::strcmp(c.key, "head_dim") && c.op == RAD_C_EQ && c.ival != dim)
                return false;
            if (!std::strcmp(op, "gemm_nt") &&
                std::strcmp(k->name, "gemm_bf16_pixtral_patch") &&
                k->domain == RAD_DOMAIN_DEVICE)
                return false;
        }
        return true;
    });
}
const RadKernelInfo* find_op(const KernelPlugin& plug, const char* op, int dim) {
    const RadKernelInfo* found = find_op_opt(plug, op, dim);
    if (!found) throw std::runtime_error(std::string("missing row ") + op);
    return found;
}
struct Buffer {
    std::vector<uint8_t> bytes;
    RadTensor t{};
    Buffer(uint32_t dt, int rows, int cols, int pitch = 0, int colstride = 1)
        : bytes(256 + (size_t)rows * (pitch ? pitch : cols * colstride) * (dt == RAD_I32 ? 4 : 2),
                0x5a) {
        t.data = bytes.data() + 128;
        t.dtype = dt;
        t.rank = cols ? 2 : 1;
        t.shape[0] = rows;
        t.stride[0] = pitch ? pitch : (cols ? cols * colstride : 1);
        if (cols) {
            t.shape[1] = cols;
            t.stride[1] = colstride;
        }
    }
    static std::unique_ptr<Buffer> ids(const std::vector<int>& ids, int planes = 1) {
        auto b = std::make_unique<Buffer>(RAD_I32, (int)ids.size(), 1);
        b->t.rank = planes == 1 ? 1 : 2;
        b->t.shape[0] = planes == 1 ? ids.size() : planes;
        b->t.shape[1] = ids.size() / planes;
        b->t.stride[0] = planes == 1 ? 1 : ids.size() / planes;
        b->t.stride[1] = 1;
        std::memcpy(b->t.data, ids.data(), ids.size() * 4);
        return b;
    }
    void fill(int seed) {
        std::mt19937 gen(seed);
        auto* p = (uint16_t*)t.data;
        for (int64_t r = 0; r < t.shape[0]; ++r)
            for (int64_t c = 0; c < t.shape[1]; ++c)
                p[r * t.stride[0] + c * t.stride[1]] =
                    rad_f32_to_bf16(((int)(gen() % 2001) - 1000) / 1700.f);
    }
};
void compare(const char* op, std::vector<Buffer*> b, std::vector<RadParam> params, int output,
             int dim = 128, bool exact = true) {
    KernelPlugin ref, gpu, gen;
    ref.open_named_or_throw("libref", false);
    gpu.open_named_or_throw("libr4d", false);
    gen.open_named_or_throw("libgeneric", false);
    auto kr = find_op(ref, op, dim);
    auto kg = find_op_opt(gpu, op, dim);
    if (!kg) kg = find_op(gen, op, dim);
    RadStreamGuard stream;
    std::vector<RadTensor> ht, dt;
    std::vector<std::vector<uint8_t>> oracle;
    std::vector<void*> alloc;
    for (auto* x : b)
        oracle.push_back(x->bytes);
    for (size_t i = 0; i < b.size(); ++i) {
        auto h = b[i]->t;
        h.data = oracle[i].data() + 128;
        ht.push_back(h);
        void* p = rad_dev_alloc(b[i]->bytes.size(), RAD_MEM_DEVICE);
        REQUIRE(p);
        alloc.push_back(p);
        REQUIRE_OK(rad_memcpy_async(p, b[i]->bytes.data(), b[i]->bytes.size(), stream));
        auto d = b[i]->t;
        d.data = (uint8_t*)p + 128;
        dt.push_back(d);
    }
    void* scratch = rad_dev_alloc(256, RAD_MEM_DEVICE);
    REQUIRE(scratch);
    RadArgs a{};
    a.t = ht.data();
    a.n_t = ht.size();
    a.p = params.data();
    a.n_p = params.size();
    REQUIRE_OK(kr->launch(&a, nullptr));
    if (kg->init) REQUIRE_OK(kg->init(params.data(), params.size(), 0, 1, &a.instance));
    a.t = dt.data();
    a.scratch = scratch;
    a.scratch_bytes = 256;
    // Multiple launches on the same queue also check scratch reuse and ordering.
    REQUIRE_OK(kg->launch(&a, stream));
    REQUIRE_OK(rad_stream_sync(stream));
    for (size_t i = 0; i < b.size(); ++i) {
        std::vector<uint8_t> got(b[i]->bytes.size());
        REQUIRE_OK(rad_memcpy_async(got.data(), alloc[i], got.size(), stream));
        REQUIRE_OK(rad_stream_sync(stream));
        if ((int)i != output) {
            CHECK(got == b[i]->bytes);
            continue;
        }
        const auto& t = b[i]->t;
        double err = 0, norm = 0, maxerr = 0;
        size_t different = 0;
        auto expected = b[i]->bytes;
        auto* e = (uint16_t*)(oracle[i].data() + 128);
        auto* g = (uint16_t*)(got.data() + 128);
        for (int64_t r = 0; r < t.shape[0]; ++r)
            for (int64_t c = 0; c < t.shape[1]; ++c) {
                size_t j = r * t.stride[0] + c * t.stride[1];
                double x = rad_bf16_to_f32(e[j]), y = rad_bf16_to_f32(g[j]);
                REQUIRE(std::isfinite(y));
                err += (x - y) * (x - y);
                norm += x * x;
                maxerr = std::max(maxerr, std::abs(x - y));
                different += e[j] != g[j];
                std::memcpy(expected.data() + 128 + 2 * j, got.data() + 128 + 2 * j, 2);
            }
        CHECK(got == expected); // All padding and both 128-byte canaries are unchanged.
        const double rel = std::sqrt(err / std::max(norm, 1e-30));
        fprintf(stderr, "    %s dim=%d relL2=%.9g maxAbs=%.9g bf16_differences=%zu\n", op, dim, rel,
                maxerr, different);
        if (exact)
            CHECK_EQ(different, (size_t)0);
        else {
            CHECK(rel <= 0.01);
            CHECK(maxerr <= 0.015);
        }
    }
    // Invalid dimensions fail synchronously before writing any operand.
    std::vector<uint8_t> before(b[output]->bytes.size()), after(before.size());
    REQUIRE_OK(rad_memcpy_async(before.data(), alloc[output], before.size(), stream));
    REQUIRE_OK(rad_stream_sync(stream));
    auto invalid = dt;
    if (!std::strcmp(op, "attn_dense"))
        invalid[0].shape[1] = 1;
    else
        invalid[0].shape[0] = 0;
    a.t = invalid.data();
    CHECK(kg->launch(&a, stream) < 0);
    invalid = dt;
    invalid[0].stride[1] = INT64_MAX;
    a.t = invalid.data();
    CHECK(kg->launch(&a, stream) < 0);
    if (kg->scratch) {
        a.t = dt.data();
        a.scratch_bytes = 0;
        CHECK_EQ(kg->launch(&a, stream), RAD_E_SCRATCH);
    }
    REQUIRE_OK(rad_memcpy_async(after.data(), alloc[output], after.size(), stream));
    REQUIRE_OK(rad_stream_sync(stream));
    CHECK(before == after);
    if (kg->fini) kg->fini(a.instance);
    for (void* p : alloc)
        rad_dev_free(p, RAD_MEM_DEVICE);
    rad_dev_free(scratch, RAD_MEM_DEVICE);
}
}
TEST(nemotron35_device_position_scale_boundary_and_row_grid_tail) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    for (int M : {4, 65539}) {
        Buffer x(RAD_BF16, M, 5, 19, 2);
        x.fill(3);
        std::vector<int> p(M);
        for (int i = 0; i < M; ++i)
            p[i] = i % 4 == 0 ? 0 : i % 4 == 1 ? 16383 : i % 4 == 2 ? 16384 : 32767;
        auto pos = Buffer::ids(p);
        compare("position_scale", {&x, pos.get()},
                {RAD_INT("M", M + 128), RAD_INT("n", 5), RAD_INT("original", 16384),
                 RAD_F64("beta", 0.1), RAD_STR("dtype", "bf16")},
                0);
    }
}
TEST(nemotron35_device_rotary_pitches_active_rows_and_reference_seams) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    for (bool pix : {false, true})
        for (int D : {64, 128}) {
            const int M = 17, H = 4, K = pix ? 4 : 1;
            Buffer x(RAD_BF16, M, (H + 2 * K) * D, (H + 2 * K) * D * 2 + 13, 2);
            x.fill(44);
            std::vector<int> p(pix ? 2 * M : M);
            for (size_t i = 0; i < p.size(); ++i)
                p[i] = pix          ? (int)(i * 7 % 110)
                       : i % 4 == 0 ? 0
                       : i % 4 == 1 ? 16383
                       : i % 4 == 2 ? 16384
                                    : 32767;
            auto pos = Buffer::ids(p, pix ? 2 : 1);
            std::vector<RadParam> pars = {RAD_INT("M", 32),
                                          RAD_INT("head_dim", D),
                                          RAD_INT("n_head", H),
                                          RAD_INT("n_head_kv", K),
                                          RAD_F64("theta", pix ? 10000 : 1000000),
                                          RAD_STR("dtype", "bf16")};
            if (!pix) {
                pars.push_back(RAD_F64("yarn_factor", 16));
                pars.push_back(RAD_F64("yarn_low", 1));
                pars.push_back(RAD_F64("yarn_high", 27));
                pars.push_back(RAD_F64("yarn_magnitude", 1));
            }
            compare(pix ? "pixtral_rope" : "ministral_rope", {&x, pos.get()}, pars, 0, D, true);
        }
}
TEST(nemotron35_device_merger_ragged_rectangular_images) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    const int M = 32, N = 37;
    Buffer x(RAD_BF16, M, N, 91, 2), y(RAD_BF16, M / 4, N * 4, 307, 2);
    x.fill(91);
    std::vector<int> p(4 * M);
    int off = 0;
    for (auto hw : {std::pair{2, 4}, std::pair{4, 6}}) {
        auto [h, w] = hw;
        for (int j = 0; j < h * w; ++j) {
            p[off + j] = j / w;
            p[M + off + j] = j % w;
            p[2 * M + off + j] = h;
            p[3 * M + off + j] = w;
        }
        off += h * w;
    }
    auto pos = Buffer::ids(p, 4);
    compare("pixtral_merge", {&x, pos.get(), &y},
            {RAD_INT("M", 64), RAD_INT("n", N), RAD_INT("merge", 2), RAD_STR("dtype", "bf16")}, 2);
}
TEST(nemotron35_device_attention_ragged_pitches_and_partial_tiles) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    for (int D : {64, 128})
        for (int G : {1, 3, 4})
            for (int M : {1, 17, 73, 129}) {
                const int H = G * 2;
                Buffer q(RAD_BF16, M, H * D, H * D + 11), k(RAD_BF16, M, 2 * D, 2 * D + 7),
                    v(RAD_BF16, M, 2 * D, 2 * D + 19), o(RAD_BF16, M, H * D, H * D + 5);
                q.fill(17);
                k.fill(35);
                v.fill(83);
                std::vector<int> cu =
                    M > 17 ? std::vector<int>{0, 1, 17, M} : std::vector<int>{0, M};
                auto c = Buffer::ids(cu);
                compare("embed_attn", {&q, &k, &v, c.get(), &o},
                        {RAD_INT("M", M + 256), RAD_INT("head_dim", D), RAD_INT("gqa", G),
                         RAD_INT("causal", 0), RAD_INT("max_seqlen", M), RAD_STR("dtype", "bf16")},
                        4, D, false);
            }
}
TEST(nemotron35_device_1b_exact_attention_head_geometry) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    const int M = 49, D = 128, H = 24, G = 3;
    Buffer q(RAD_BF16, M, H * D, H * D + 13), k(RAD_BF16, M, 8 * D, 8 * D + 7),
        v(RAD_BF16, M, 8 * D, 8 * D + 11), o(RAD_BF16, M, H * D, H * D + 5);
    q.fill(19);
    k.fill(37);
    v.fill(85);
    auto cu = Buffer::ids({0, 1, 18, M});
    compare("embed_attn", {&q, &k, &v, cu.get(), &o},
            {RAD_INT("M", M), RAD_INT("head_dim", D), RAD_INT("gqa", G), RAD_INT("causal", 0),
             RAD_INT("max_seqlen", 31), RAD_STR("dtype", "bf16")},
            4, D, false);
}
TEST(nemotron35_device_combined_tokens_exceed_context_without_splitting_segments) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    const int M = 32770, D = 64;
    Buffer q(RAD_BF16, M, D, D + 3), k(RAD_BF16, M, D, D + 5), v(RAD_BF16, M, D, D + 7),
        o(RAD_BF16, M, D, D + 11);
    q.fill(32);
    k.fill(53);
    v.fill(81);
    std::vector<int> cu(M + 1);
    for (int i = 0; i <= M; ++i)
        cu[i] = i;
    auto c = Buffer::ids(cu);
    compare("embed_attn", {&q, &k, &v, c.get(), &o},
            {RAD_INT("M", 65536), RAD_INT("head_dim", D), RAD_INT("gqa", 1), RAD_INT("causal", 0),
             RAD_INT("max_seqlen", 1), RAD_STR("dtype", "bf16")},
            4, D, true);
}
TEST(nemotron35_device_patch_projection_588_tail_and_pitched_rows) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    for (int M : {1, 17, 65})
        for (int N : {37, 64, 1024}) {
            Buffer a(RAD_BF16, M, 588, 599), w(RAD_BF16, N, 588, 607), y(RAD_BF16, M, N, N + 5);
            a.fill(17);
            w.fill(91);
            compare("gemm_nt", {&a, &w, &y},
                    {RAD_INT("M", 128), RAD_INT("N", N), RAD_INT("K", 588),
                     RAD_STR("dtype", "bf16")},
                    2, 128, true);
        }
}

TEST(nemotron35_device_rerank_pool_bf16_sum_rounding_ragged_strides_and_tails) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0)
        SKIP("no card libr4d runs on");
    for (int N : {7, 37, 257, 4096}) {
        Buffer x(RAD_BF16, 10, N, 2 * N + 3, 2), y(RAD_BF16, 3, N, 2 * N + 7, 2);
        x.fill(3508);
        auto cu = Buffer::ids({0, 3, 9, 10});
        compare("seg_mean_bf16_sum", {&x, cu.get(), &y},
                {RAD_INT("M", 64), RAD_INT("n", N), RAD_STR("dtype", "bf16")}, 2, 0, true);
    }
}

TEST(nemotron35_device_rerank_pool_full_context_and_sequence_grid_boundary) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0)
        SKIP("no card libr4d runs on");
    for (bool many : {false, true}) {
        const int M = many ? 65539 : 32768, S = many ? M : 3, N = 7;
        Buffer x(RAD_BF16, M, N, 11), y(RAD_BF16, S, N, 13);
        x.fill(3509);
        std::vector<int> lengths = {0, 257, 16384, M};
        if (many) {
            lengths.resize(M + 1);
            for (int i = 0; i <= M; ++i)
                lengths[i] = i;
        }
        auto cu = Buffer::ids(lengths);
        compare("seg_mean_bf16_sum", {&x, cu.get(), &y},
                {RAD_INT("M", M), RAD_INT("n", N), RAD_STR("dtype", "bf16")}, 2, 0, true);
    }
}

TEST(nemotron35_device_attn_dense_h128_all_gqa_and_long_seq_tiles) {
    if (!rad_has_device()) SKIP("explicit R9700 card run required");
    for (int G : {1, 2, 3, 4, 5, 6, 7, 8}) {
        const int M = 73, D = 128, H = G * 2;
        Buffer q(RAD_BF16, M, H * D, H * D + 16), k(RAD_BF16, M, 2 * D, 2 * D + 8),
            v(RAD_BF16, M, 2 * D, 2 * D + 16), o(RAD_BF16, M, H * D, H * D + 8);
        q.fill(100 + G);
        k.fill(200 + G);
        v.fill(300 + G);
        auto c = Buffer::ids({0, 1, 17, M});
        compare("attn_dense", {&q, &k, &v, c.get(), &o},
                {RAD_INT("M", M + 128), RAD_INT("head_dim", D), RAD_INT("gqa", G),
                 RAD_INT("causal", 0), RAD_INT("max_seqlen", M), RAD_STR("dtype", "bf16")},
                4, D, false);
    }
    // Exercise the NQB=4 long-sequence launch (max_q >= 2048 * num_seqs) for 1B (gqa 3) and 8B (gqa 4).
    for (int G : {3, 4}) {
        const int M = 2065, D = 128, H = G * 2;
        Buffer q(RAD_BF16, M, H * D), k(RAD_BF16, M, 2 * D), v(RAD_BF16, M, 2 * D),
            o(RAD_BF16, M, H * D);
        q.fill(400 + G);
        k.fill(500 + G);
        v.fill(600 + G);
        auto c = Buffer::ids({0, M});
        compare("attn_dense", {&q, &k, &v, c.get(), &o},
                {RAD_INT("M", M), RAD_INT("head_dim", D), RAD_INT("gqa", G), RAD_INT("causal", 0),
                 RAD_INT("max_seqlen", M), RAD_STR("dtype", "bf16")},
                4, D, false);
    }
}

RAD_TEST_MAIN()
