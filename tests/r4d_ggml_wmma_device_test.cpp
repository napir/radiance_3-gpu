// r4d_ggml_wmma_device_test.cpp -- gemm_nt_ggml, logits_gemm_ggml and moe_gemm_ggml at decode
// heights over IQ2_XXS and Q8_0 blocks on the actual card (r4d_ggml_wmma.hip, reached through the
// rows' own entry), and over IQ3_XXS blocks, which the rows' decode kernels take.
//
// Builds random llama.cpp blocks (the stored form: blocks row after row), runs the rows at M = 1, 8,
// 17 and 48 and holds the result to a double dequant reference by llama.cpp's formulas at the output
// rounding. Then the decode band's two promises: a row has the same bits at every M, and an
// expert's moe output row has the bits of the gemm's for that row and expert. Above the band the
// IQ2_XXS rows go to gg_wm_kernel (r4d_ds41_ggml.hip), held to the same reference and the same
// promise. Ordinary host CTest skips this; the explicit card entry is the hardware gate. No model
// weights required.
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_device.h"
#include "rad_plugin.h"
#include "plugin_loader.h"
#include "rad_dev_buf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
/* REQUIRE for the helpers that return a value (REQUIRE returns void): the runner reports the throw
 * as the case's failure. */
#define ENSURE_OK(expr)                                                                       \
    do { const int rc_ = (expr);                                                              \
         if (rc_ != RAD_OK) throw std::runtime_error(#expr " = " + std::to_string(rc_)); } while (0)

namespace {

/* llama.cpp's iq2xxs_grid (ggml-common.h): 256 rows of 8 bytes, each byte 8, 25 or 43. */
const uint64_t kGrid[256] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x08080808082b0808ull,
    0x08080808082b082bull, 0x08080808082b2b08ull, 0x08080808082b2b2bull, 0x0808080819080819ull,
    0x0808080819081908ull, 0x0808080819190808ull, 0x0808080819192b08ull, 0x08080808192b0819ull,
    0x08080808192b1908ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b082b2bull,
    0x080808082b2b082bull, 0x0808081908080819ull, 0x0808081908081908ull, 0x0808081908190808ull,
    0x0808081908191919ull, 0x0808081919080808ull, 0x080808192b081908ull, 0x080808192b192b08ull,
    0x0808082b08080808ull, 0x0808082b0808082bull, 0x0808082b082b082bull, 0x0808082b2b08082bull,
    0x0808190808080819ull, 0x0808190808081908ull, 0x0808190808190808ull, 0x08081908082b0819ull,
    0x08081908082b1908ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819082b08ull,
    0x08081908192b0808ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b190808ull,
    0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull, 0x0808191908082b08ull,
    0x08081919082b0808ull, 0x080819191908192bull, 0x08081919192b2b19ull, 0x080819192b080808ull,
    0x080819192b190819ull, 0x0808192b08082b19ull, 0x0808192b08190808ull, 0x0808192b19080808ull,
    0x0808192b2b081908ull, 0x0808192b2b2b1908ull, 0x08082b0808080808ull, 0x08082b0808081919ull,
    0x08082b0808082b08ull, 0x08082b0808191908ull, 0x08082b08082b2b08ull, 0x08082b0819080819ull,
    0x08082b0819081908ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b082b082b08ull,
    0x08082b1908081908ull, 0x08082b1919080808ull, 0x08082b2b0808082bull, 0x08082b2b08191908ull,
    0x0819080808080819ull, 0x0819080808081908ull, 0x0819080808190808ull, 0x08190808082b0819ull,
    0x0819080819080808ull, 0x08190808192b0808ull, 0x081908082b081908ull, 0x081908082b190808ull,
    0x081908082b191919ull, 0x0819081908080808ull, 0x0819081908082b08ull, 0x08190819082b0808ull,
    0x0819081919190808ull, 0x0819081919192b2bull, 0x081908192b080808ull, 0x0819082b082b1908ull,
    0x0819082b19081919ull, 0x0819190808080808ull, 0x0819190808082b08ull, 0x08191908082b0808ull,
    0x08191908082b1919ull, 0x0819190819082b19ull, 0x081919082b080808ull, 0x0819191908192b08ull,
    0x08191919192b082bull, 0x0819192b08080808ull, 0x0819192b0819192bull, 0x08192b0808080819ull,
    0x08192b0808081908ull, 0x08192b0808190808ull, 0x08192b0819080808ull, 0x08192b082b080819ull,
    0x08192b1908080808ull, 0x08192b1908081919ull, 0x08192b192b2b0808ull, 0x08192b2b19190819ull,
    0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808082b2bull, 0x082b080819081908ull,
    0x082b0808192b0819ull, 0x082b08082b080808ull, 0x082b08082b08082bull, 0x082b0819082b2b19ull,
    0x082b081919082b08ull, 0x082b082b08080808ull, 0x082b082b0808082bull, 0x082b190808080819ull,
    0x082b190808081908ull, 0x082b190808190808ull, 0x082b190819080808ull, 0x082b19081919192bull,
    0x082b191908080808ull, 0x082b191919080819ull, 0x082b1919192b1908ull, 0x082b192b2b190808ull,
    0x082b2b0808082b08ull, 0x082b2b08082b0808ull, 0x082b2b082b191908ull, 0x082b2b2b19081908ull,
    0x1908080808080819ull, 0x1908080808081908ull, 0x1908080808190808ull, 0x1908080808192b08ull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x1908080819080808ull, 0x1908080819082b08ull,
    0x190808081919192bull, 0x19080808192b0808ull, 0x190808082b080819ull, 0x190808082b081908ull,
    0x190808082b190808ull, 0x1908081908080808ull, 0x19080819082b0808ull, 0x19080819192b0819ull,
    0x190808192b080808ull, 0x190808192b081919ull, 0x1908082b08080819ull, 0x1908082b08190808ull,
    0x1908082b19082b08ull, 0x1908082b1919192bull, 0x1908082b192b2b08ull, 0x1908190808080808ull,
    0x1908190808082b08ull, 0x19081908082b0808ull, 0x190819082b080808ull, 0x190819082b192b19ull,
    0x190819190819082bull, 0x19081919082b1908ull, 0x1908192b08080808ull, 0x19082b0808080819ull,
    0x19082b0808081908ull, 0x19082b0808190808ull, 0x19082b0819080808ull, 0x19082b0819081919ull,
    0x19082b1908080808ull, 0x19082b1919192b08ull, 0x19082b19192b0819ull, 0x19082b192b08082bull,
    0x19082b2b19081919ull, 0x19082b2b2b190808ull, 0x1919080808080808ull, 0x1919080808082b08ull,
    0x1919080808190819ull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x191908082b080808ull,
    0x191908082b082b08ull, 0x1919081908081908ull, 0x191908191908082bull, 0x191908192b2b1908ull,
    0x1919082b2b190819ull, 0x191919082b190808ull, 0x191919082b19082bull, 0x1919191908082b2bull,
    0x1919192b08080819ull, 0x1919192b19191908ull, 0x19192b0808080808ull, 0x19192b0808190819ull,
    0x19192b0808192b19ull, 0x19192b08192b1908ull, 0x19192b1919080808ull, 0x19192b2b08082b08ull,
    0x192b080808081908ull, 0x192b080808190808ull, 0x192b080819080808ull, 0x192b0808192b2b08ull,
    0x192b081908080808ull, 0x192b081919191919ull, 0x192b082b08192b08ull, 0x192b082b192b0808ull,
    0x192b190808080808ull, 0x192b190808081919ull, 0x192b191908190808ull, 0x192b19190819082bull,
    0x192b19192b081908ull, 0x192b2b081908082bull, 0x2b08080808080808ull, 0x2b0808080808082bull,
    0x2b08080808082b2bull, 0x2b08080819080819ull, 0x2b0808082b08082bull, 0x2b08081908081908ull,
    0x2b08081908192b08ull, 0x2b08081919080808ull, 0x2b08082b08190819ull, 0x2b08190808080819ull,
    0x2b08190808081908ull, 0x2b08190808190808ull, 0x2b08190808191919ull, 0x2b08190819080808ull,
    0x2b081908192b0808ull, 0x2b08191908080808ull, 0x2b0819191908192bull, 0x2b0819192b191908ull,
    0x2b08192b08082b19ull, 0x2b08192b19080808ull, 0x2b08192b192b0808ull, 0x2b082b080808082bull,
    0x2b082b1908081908ull, 0x2b082b2b08190819ull, 0x2b19080808081908ull, 0x2b19080808190808ull,
    0x2b190808082b1908ull, 0x2b19080819080808ull, 0x2b1908082b2b0819ull, 0x2b1908190819192bull,
    0x2b1908192b080808ull, 0x2b19082b19081919ull, 0x2b19190808080808ull, 0x2b191908082b082bull,
    0x2b19190819081908ull, 0x2b19191919190819ull, 0x2b192b082b080819ull, 0x2b192b19082b0808ull,
    0x2b2b08080808082bull, 0x2b2b080819190808ull, 0x2b2b08082b081919ull, 0x2b2b081908082b19ull,
    0x2b2b082b08080808ull, 0x2b2b190808192b08ull, 0x2b2b2b0819190808ull, 0x2b2b2b1908081908ull,
};

/* llama.cpp's iq3xxs_grid (ggml-common.h): 256 rows of 4 bytes. */
const uint32_t kGrid3[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

double h2d(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    const double v = e ? std::ldexp(1.0 + m / 1024.0, e - 15) : std::ldexp(m / 1024.0, -14);
    return s ? -v : v;
}

/* One weight in the stored form, and its values by llama.cpp's dequant. */
enum Ty { kQ8, kIq2, kIq3 };
struct Weight {
    Ty ty;
    int N, K, bb;   /* bb: bytes a block */
    long long rb;   /* row bytes */
    std::vector<uint8_t> w;
    Weight(Ty ty_, int N_, int K_, unsigned seed) : ty(ty_), N(N_), K(K_) {
        const int qk = ty == kQ8 ? 32 : 256;
        bb = ty == kQ8 ? 34 : ty == kIq2 ? 66 : 98;
        rb = (long long)(K / qk) * bb;
        w.resize((size_t)rb * N);
        std::mt19937 g(seed);
        for (auto& b : w) b = (uint8_t)(g() & 0xffu);
        for (int n = 0; n < N; ++n)
            for (int b = 0; b < K / qk; ++b) {   /* d: a positive normal f16, 2^-8 .. 2^-7 */
                uint8_t* p = &w[(size_t)n * rb + (size_t)b * bb];
                const uint16_t d = (uint16_t)(0x1c00u + g() % 0x0800u);
                p[0] = (uint8_t)(d & 0xffu);
                p[1] = (uint8_t)(d >> 8);
            }
    }
    const char* name() const { return ty == kQ8 ? "q8_0" : ty == kIq2 ? "iq2_xxs" : "iq3_xxs"; }
    double val(int n, int k) const {
        const uint8_t* r = &w[(size_t)n * rb];
        if (ty == kQ8) {
            const uint8_t* b = r + (size_t)(k / 32) * 34;
            return h2d((uint16_t)(b[0] | (b[1] << 8))) * (double)(int8_t)b[2 + k % 32];
        }
        const uint8_t* b = r + (size_t)(k / 256) * bb;
        const int kk = k % 256, u = kk / 32, G = (kk % 32) / 8, t = kk % 8;
        if (ty == kIq3) {   /* 64 grid bytes (two a group of 8 values), then a scale and signs word a 32 */
            uint32_t a;
            std::memcpy(&a, b + 66 + 4 * u, 4);
            const double db = h2d((uint16_t)(b[0] | (b[1] << 8))) * (0.5 + (a >> 28)) * 0.5;
            const int gv = (int)((kGrid3[b[2 + 8 * u + 2 * G + t / 4]] >> (8 * (t % 4))) & 255u);
            const uint32_t sx = (a >> (7 * G)) & 127u;
            const uint32_t sg = sx | ((uint32_t)(__builtin_popcount(sx) & 1) << 7);
            return ((sg >> t) & 1u) ? -db * gv : db * gv;
        }
        uint32_t a0, a1;
        std::memcpy(&a0, b + 2 + 8 * u, 4);
        std::memcpy(&a1, b + 6 + 8 * u, 4);
        const double db = h2d((uint16_t)(b[0] | (b[1] << 8))) * (0.5 + (a1 >> 28)) * 0.25;
        const int gv = (int)((kGrid[(a0 >> (8 * G)) & 255u] >> (8 * t)) & 255u);
        const uint32_t sx = (a1 >> (7 * G)) & 127u;
        const uint32_t sg = sx | ((uint32_t)(__builtin_popcount(sx) & 1) << 7);
        return ((sg >> t) & 1u) ? -db * gv : db * gv;
    }
};

using Dev = RadDevPool;

/* gemm_nt_ggml (bf16 out) or logits_gemm_ggml (f32 out) at M rows; returns the output bits. `chain`: the
 * chained form (r4d_chain.h), which finds no engine record here and so does not wait. */
std::vector<uint8_t> gemm(const RadKernelInfo* kg, const Weight& W, const std::vector<uint16_t>& x,
                          int M, bool logits, RadStream s, bool chain = false) {
    Dev d;
    const int N = W.N, K = W.K, ob = logits ? 4 : 2;
    void* dw = d.put(W.w.data(), W.w.size(), s);
    void* dx = d.put(x.data(), (size_t)M * K * 2, s);
    void* dy = d.put(nullptr, (size_t)M * N * ob, s);
    RadTensor t[3] = { rad_tensor_2d(dx, RAD_BF16, M, K), rad_tensor_2d(dw, RAD_U8, N, W.rb),
                       rad_tensor_2d(dy, logits ? RAD_F32 : RAD_BF16, M, N) };
    std::vector<RadParam> p = { RAD_STR("type", W.name()), RAD_INT("M", M) };
    if (logits) { p.push_back(RAD_INT("n_vocab", N)); p.push_back(RAD_INT("n_embd", K)); }
    else { p.push_back(RAD_INT("N", N)); p.push_back(RAD_INT("K", K)); }
    p.push_back(RAD_STR("dtype", "bf16"));
    if (chain) p.push_back(RAD_INT("chain", 1));
    RadArgs a{};
    a.t = t;
    a.n_t = 3;
    a.p = p.data();
    a.n_p = p.size();
    ENSURE_OK(kg->launch(&a, s));
    std::vector<uint8_t> got((size_t)M * N * ob);
    ENSURE_OK(rad_memcpy_async(got.data(), dy, got.size(), s));
    ENSURE_OK(rad_stream_sync(s));
    return got;
}

/* The double reference of the first M rows against the output: f32 sums miss the exact sum by at
 * most K * eps32 * l1, and both round to the output dtype. */
void check(const Weight& W, const std::vector<uint16_t>& x, const std::vector<uint8_t>& got, int M,
           bool logits) {
    const int N = W.N, K = W.K;
    const double eps32 = 1.1982616e-7, outr = logits ? 1e-6 : 0.008;
    double worst = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; n += (n % 97 == 0 ? 1 : 13)) {
            double r = 0, l1 = 0;
            for (int k = 0; k < K; ++k) {
                const double t = W.val(n, k) * rad_bf16_to_f32(x[(size_t)m * K + k]);
                r += t;
                l1 += std::fabs(t);
            }
            double g;
            if (logits) { float f; std::memcpy(&f, &got[((size_t)m * N + n) * 4], 4); g = f; }
            else g = rad_bf16_to_f32(*(const uint16_t*)&got[((size_t)m * N + n) * 2]);
            REQUIRE(std::isfinite(g));
            worst = std::max(worst, std::fabs(g - r) / (std::fabs(r) + 1e-6));
            CHECK(std::fabs(g - r) <= 2.0 * eps32 * K * l1 + outr * std::fmax(std::fabs(g), std::fabs(r)) + 1e-30);
        }
    fprintf(stderr, "    %s %s N=%d K=%d M=%d worstRel=%.3g\n", logits ? "logits" : "gemm",
            W.name(), N, K, M, worst);
}

std::vector<uint16_t> acts(int M, int K, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<uint16_t> x((size_t)M * K);
    for (auto& v : x) v = rad_f32_to_bf16(u(g));
    return x;
}

/* M = 48 checked against the reference, then M = 1, 8, 17: their rows have the bits of M = 48's. */
void band(const RadKernelInfo* kg, const Weight& W, bool logits, RadStream s) {
    const auto x = acts(48, W.K, 0xacu + (unsigned)W.N);
    const auto g48 = gemm(kg, W, x, 48, logits, s);
    check(W, x, g48, 48, logits);
    for (int M : { 1, 8, 17 }) {
        for (bool chain : { false, true }) {   /* the chained form: the plain form's bits */
            const auto g = gemm(kg, W, x, M, logits, s, chain);
            CHECK(std::memcmp(g.data(), g48.data(), g.size()) == 0);
        }
    }
}

/* Above the decode band gemm_nt_ggml takes IQ2_XXS rows to gg_wm_kernel, which builds its B
 * fragments from the grid table and puts the sign bits in place itself: M = 200 (full blocks of row
 * tiles and a partial one) checked against the reference, then M = 49, 64 and 96: their rows have
 * the bits of M = 200's, whichever row tiles a block the launch picks for each (on a 32-WGP card,
 * K = 4096 runs 96 rows three a block and the others four; K = 1024 runs every M three a block). */
void prefill(const RadKernelInfo* kg, const Weight& W, RadStream s) {
    const auto x = acts(200, W.K, 0x5eu + (unsigned)W.N);
    const auto g200 = gemm(kg, W, x, 200, false, s);
    check(W, x, g200, 200, false);
    for (int M : { 49, 64, 96 }) {
        const auto g = gemm(kg, W, x, M, false, s);
        CHECK(std::memcmp(g.data(), g200.data(), g.size()) == 0);
    }
}

/* FNV-1a of an output: a line a launch, so two libraries' runs of one case can be compared. */
unsigned long long fnv(const void* p, size_t n) {
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t*)p)[i]) * 1099511628211ull;
    return h;
}

/* A routed row against row m of its expert's gemm (rows of them): equal, or a line that says how
 * they differ: how many values, the first and the last, how many of the routed ones are zero (never
 * written), and whether the row is another token's. `any_nan`: where the gemm's value is a NaN the
 * routed one has to be a NaN, of any sign and payload; every other value keeps its bits. */
bool routed_row_is(const uint16_t* yr, const std::vector<uint8_t>& ge, int rows, int N, int m, int i, int e, int k,
                   int of_e, bool any_nan = false) {
    const uint8_t* gr = &ge[(size_t)m * N * 2];
    if (!std::memcmp(yr, gr, (size_t)N * 2)) return true;
    auto is_nan = [](uint16_t v) { return (v & 0x7fffu) > 0x7f80u; };
    int bad = 0, first = -1, last = -1, zeros = 0, other = -1;
    uint16_t g0 = 0;
    for (int n = 0; n < N; ++n) {
        uint16_t g;
        std::memcpy(&g, gr + (size_t)n * 2, 2);
        if (yr[n] == g || (any_nan && is_nan(yr[n]) && is_nan(g))) continue;
        if (first < 0) { first = n; g0 = g; }
        last = n;
        ++bad;
        zeros += yr[n] == 0;
    }
    if (!bad) return true;
    for (int q = 0; q < rows; ++q)
        if (q != m && !std::memcmp(yr, &ge[(size_t)q * N * 2], (size_t)N * 2)) other = q;
    fprintf(stderr, "    ROW i=%d expert=%d (row %d of its %d) token=%d: %d of %d values differ, n=%d (routed=%04x "
                    "gemm=%04x) to n=%d, %d of them routed zeros, the gemm's row %d instead\n",
            i, e, k, of_e, m, bad, N, first, (unsigned)yr[first], (unsigned)g0, last, zeros, other);
    return false;
}

/* moe_gemm_ggml over ne IQ2_XXS experts, 8 tokens at top 9 (a speculative verify of depth 7), a
 * dropped slot among them: every output row is the gemm's row for its token and expert, bit for
 * bit, and the dropped slot's row is the gemm's for a row of zeros: zeros, or with `bad` the NaN a
 * zero times an Inf or NaN block scale is. `bad`: such scales in the dropped slot's expert, and 36
 * tokens at top 8 that all take the last expert (three passes of its rows). IQ3_XXS: the routed
 * decode kernel never computes a dropped slot, its row is zeros with any scales; and with `bad` a
 * row of the expert with such scales is held to the gemm's numbers and to a NaN where the gemm
 * has one, not to which NaN: the routed kernel and the GEMV do not always write a NaN of the same
 * sign there, with or without the IQ3_XXS decode paths. */
void moe(const RadKernelInfo* km, const RadKernelInfo* kg, int N, int K, RadStream s, int ne = 64, bool bad = false,
         Ty ty = kIq2) {
    const int top_k = bad ? 8 : 9, tok = bad ? 36 : 8, T = tok * top_k;
    auto x = acts(tok, K, 0x77u);
    x.resize((size_t)(tok + 1) * K, 0);   /* a last row of zeros: what a dropped slot multiplies */
    std::mt19937 g(5);
    std::vector<std::vector<int>> by(ne);
    for (int t = 0; t < tok; ++t) {
        std::vector<int> p(ne);
        for (int i = 0; i < ne; ++i) p[i] = i;
        std::shuffle(p.begin(), p.end(), g);
        if (bad) std::swap(p[0], *std::find(p.begin(), p.end(), ne - 1));
        for (int j = 0; j < top_k; ++j) by[p[j]].push_back(t * top_k + j);
    }
    std::vector<int32_t> sorted, off(ne + 1, 0);
    for (int e = 0; e < ne; ++e) {
        off[e] = (int32_t)sorted.size();
        for (int f : by[e]) sorted.push_back(f);
    }
    off[ne] = (int32_t)sorted.size();
    const int dropped = 3;
    sorted[dropped] = -1;
    std::vector<Weight> ex;
    std::vector<uint8_t> all;
    for (int e = 0; e < ne; ++e) {
        ex.emplace_back(ty, N, K, 0x900u + (unsigned)e);
        if (bad && off[e] <= dropped && dropped < off[e + 1])
            for (int n = 0; n < N; ++n) {
                if (n % 3 == 0) continue;
                static const uint16_t nf[] = { 0x7c00, 0xfc00, 0x7e01, 0xfe55 };
                std::memcpy(&ex.back().w[(size_t)n * ex.back().rb + (size_t)(n % (K / 256)) * ex.back().bb], &nf[n % 4], 2);
            }
        all.insert(all.end(), ex.back().w.begin(), ex.back().w.end());
    }
    const long long rb = ex[0].rb;
    Dev d;
    void* dw = d.put(all.data(), all.size(), s);
    void* dx = d.put(x.data(), x.size() * 2, s);
    void* dso = d.put(sorted.data(), sorted.size() * 4, s);
    void* dof = d.put(off.data(), off.size() * 4, s);
    void* dy = d.put(nullptr, (size_t)T * N * 2, s);
    RadTensor W{};
    W.data = dw;
    W.dtype = RAD_U8;
    W.rank = 3;
    W.shape[0] = ne; W.shape[1] = N; W.shape[2] = rb;
    W.stride[0] = N * rb; W.stride[1] = rb; W.stride[2] = 1;
    RadTensor so{}, of{};
    so.data = dso; so.dtype = RAD_I32; so.rank = 1; so.shape[0] = T; so.stride[0] = 1;
    of.data = dof; of.dtype = RAD_I32; of.rank = 1; of.shape[0] = ne + 1; of.stride[0] = 1;
    RadTensor t[5] = { rad_tensor_2d(dx, RAD_BF16, tok, K), W, so, of, rad_tensor_2d(dy, RAD_BF16, T, N) };
    std::vector<RadParam> p = { RAD_STR("type", ex[0].name()), RAD_INT("N", N), RAD_INT("K", K),
                                RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
                                RAD_STR("a_order", "token"), RAD_STR("dtype", "bf16") };
    RadArgs a{};
    a.t = t;
    a.n_t = 5;
    a.p = p.data();
    a.n_p = p.size();
    REQUIRE_OK(km->launch(&a, s));
    std::vector<uint16_t> y((size_t)T * N);
    REQUIRE_OK(rad_memcpy_async(y.data(), dy, y.size() * 2, s));
    REQUIRE_OK(rad_stream_sync(s));
    {   /* the chained form into a second output: the plain form's bits */
        void* dy2 = d.put(nullptr, (size_t)T * N * 2, s);
        t[4] = rad_tensor_2d(dy2, RAD_BF16, T, N);
        p.push_back(RAD_INT("chain", 1));
        a.p = p.data();
        a.n_p = p.size();
        REQUIRE_OK(km->launch(&a, s));
        std::vector<uint16_t> yc((size_t)T * N);
        REQUIRE_OK(rad_memcpy_async(yc.data(), dy2, yc.size() * 2, s));
        REQUIRE_OK(rad_stream_sync(s));
        CHECK(yc == y);
    }
    int rows = 0, gdiff = 0;
    for (int e = 0; e < ne; ++e) {
        if (off[e + 1] == off[e]) continue;
        const auto ge = gemm(kg, ex[e], x, tok + 1, false, s);
        {   /* the reference itself at another row count: the same rows */
            const auto gt = gemm(kg, ex[e], x, tok, false, s);
            if (std::memcmp(gt.data(), ge.data(), gt.size()) != 0) {
                int nb = 0;
                for (size_t q = 0; q < gt.size(); q += 2) nb += gt[q] != ge[q] || gt[q + 1] != ge[q + 1];
                fprintf(stderr, "    GEMM expert=%d: its rows at M=%d and at M=%d differ in %d values\n", e, tok, tok + 1, nb);
                ++gdiff;
            }
        }
        for (int i = off[e]; i < off[e + 1]; ++i) {
            const uint16_t* yr = &y[(size_t)i * N];
            if (i == dropped) {
                const bool zeros = std::all_of(yr, yr + N, [](uint16_t v) { return v == 0; });
                if (ty == kIq3) {
                    CHECK(zeros);
                    continue;
                }
                CHECK(std::memcmp(yr, &ge[(size_t)tok * N * 2], (size_t)N * 2) == 0);
                CHECK(zeros == !bad);
                continue;
            }
            CHECK(routed_row_is(yr, ge, tok + 1, N, sorted[i] / top_k, i, e, i - off[e], off[e + 1] - off[e],
                                bad && ty == kIq3));
            ++rows;
        }
    }
    CHECK_EQ(gdiff, 0);
    fprintf(stderr, "    moe %s N=%d K=%d, %d experts%s: %d rows against the gemm's, y=%016llx\n", ex[0].name(), N, K, ne,
            bad ? ", Inf and NaN scales" : "", rows, fnv(y.data(), y.size() * 2));
}

/* A decode step's routing as one rank of three sees it: `tok` tokens at top_k over 3 * ne experts,
 * of which this rank holds the first ne, so its T = tok * top_k slots are mostly without an expert
 * (off[ne] < T < ne). The launch walks the experts that have rows (r4d_ggml_wmma_moe), and every
 * routed row is the gemm's row for its token and expert, bit for bit, plain and chained.
 * `hot`: an expert every token routes to (more
 * than 16 rows, two passes); `tok` 0: one token with nothing routed here, which must still finish. */
void moe_rank(const RadKernelInfo* km, const RadKernelInfo* kg, int N, int K, RadStream s, Ty ty = kIq2) {
    const int ne = 64;
    std::vector<Weight> ex;
    std::vector<uint8_t> all;
    for (int e = 0; e < ne; ++e) {
        ex.emplace_back(ty, N, K, 0xa00u + (unsigned)e);
        all.insert(all.end(), ex.back().w.begin(), ex.back().w.end());
    }
    const long long rb = ex[0].rb;
    Dev d;
    void* dw = d.put(all.data(), all.size(), s);
    RadTensor W{};
    W.data = dw;
    W.dtype = RAD_U8;
    W.rank = 3;
    W.shape[0] = ne; W.shape[1] = N; W.shape[2] = rb;
    W.stride[0] = N * rb; W.stride[1] = rb; W.stride[2] = 1;
    struct Case { int tok, top_k, hot; };
    std::mt19937 g(11);
    for (const Case& cs : { Case{ 1, 6, -1 }, Case{ 2, 6, -1 }, Case{ 8, 6, -1 }, Case{ 24, 2, 5 }, Case{ 0, 6, -1 } }) {
        const int tok = cs.tok ? cs.tok : 1, top_k = cs.top_k, T = tok * top_k;
        REQUIRE(T < ne);
        const auto x = acts(tok, K, 0x99u + (unsigned)T);
        std::vector<std::vector<int>> by(ne);
        for (int t = 0; t < cs.tok; ++t) {
            std::vector<int> p(3 * ne);
            for (int i = 0; i < 3 * ne; ++i) p[i] = i;
            std::shuffle(p.begin(), p.end(), g);
            if (cs.hot >= 0) std::swap(p[0], *std::find(p.begin(), p.end(), cs.hot));
            for (int j = 0; j < top_k; ++j)
                if (p[j] < ne) by[p[j]].push_back(t * top_k + j);
        }
        std::vector<int32_t> sorted, off(ne + 1, 0);
        int live = 0;
        for (int e = 0; e < ne; ++e) {
            off[e] = (int32_t)sorted.size();
            for (int f : by[e]) sorted.push_back(f);
            live += !by[e].empty();
        }
        const int rows = (int)sorted.size();
        off[ne] = rows;
        const int dropped = rows > 1 ? 1 : -1;
        const auto routed = sorted;
        if (dropped >= 0) sorted[dropped] = -1;
        sorted.resize(T, -1);
        void* dx = d.put(x.data(), x.size() * 2, s);
        void* dso = d.put(sorted.data(), sorted.size() * 4, s);
        void* dof = d.put(off.data(), off.size() * 4, s);
        RadTensor so{}, of{};
        so.data = dso; so.dtype = RAD_I32; so.rank = 1; so.shape[0] = T; so.stride[0] = 1;
        of.data = dof; of.dtype = RAD_I32; of.rank = 1; of.shape[0] = ne + 1; of.stride[0] = 1;
        std::vector<uint16_t> y[2];
        for (int chain = 0; chain < 2; ++chain) {   /* the rows past off[ne] are nobody's: not compared */
            void* dy = d.put(nullptr, (size_t)T * N * 2, s);
            RadTensor t[5] = { rad_tensor_2d(dx, RAD_BF16, tok, K), W, so, of, rad_tensor_2d(dy, RAD_BF16, T, N) };
            std::vector<RadParam> p = { RAD_STR("type", ex[0].name()), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("n_expert", ne),
                                        RAD_INT("top_k", top_k), RAD_STR("a_order", "token"), RAD_STR("dtype", "bf16") };
            if (chain) p.push_back(RAD_INT("chain", 1));
            RadArgs a{};
            a.t = t;
            a.n_t = 5;
            a.p = p.data();
            a.n_p = p.size();
            REQUIRE_OK(km->launch(&a, s));
            y[chain].resize((size_t)rows * N);
            if (rows) REQUIRE_OK(rad_memcpy_async(y[chain].data(), dy, y[chain].size() * 2, s));
            REQUIRE_OK(rad_stream_sync(s));
        }
        CHECK(y[1] == y[0]);
        for (int e = 0; e < ne; ++e) {
            if (off[e + 1] == off[e]) continue;
            const auto ge = gemm(kg, ex[e], x, tok, false, s);
            for (int i = off[e]; i < off[e + 1]; ++i) {
                const uint16_t* yr = &y[0][(size_t)i * N];
                if (i == dropped) CHECK(std::all_of(yr, yr + N, [](uint16_t v) { return v == 0; }));
                else CHECK(routed_row_is(yr, ge, tok, N, routed[i] / top_k, i, e, i - off[e], off[e + 1] - off[e]));
            }
        }
        fprintf(stderr, "    moe rank %s N=%d K=%d: %d tokens at top %d, %d of %d slots live, %d rows, y=%016llx\n", ex[0].name(),
                N, K, cs.tok, top_k, live, T, rows, fnv(y[0].data(), y[0].size() * 2));
    }
}

}  // namespace

TEST(ggml_wmma_device_rows_match_the_dequant_and_keep_their_bits) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    KernelPlugin lib;
    lib.open_named_or_throw("libr4d", false);
    auto* g256 = lib.row_or_throw("gemm_nt_ggml_qk256_gemv");
    auto* g32 = lib.row_or_throw("gemm_nt_ggml_qk32_gemv");
    auto* l32 = lib.row_or_throw("logits_gemm_ggml_qk32_gemv");
    auto* m256 = lib.row_or_throw("moe_gemm_ggml_qk256_gemv");
    RadStreamGuard s;
    /* Nemotron-3.5-Bolt-74B's shapes: the IQ2_XXS shared experts and a short-K expert, the Q8_0
     * latent projections and attention, and a Q8_0 head. */
    band(g256, Weight(kIq2, 5376, 4096, 1), false, s);
    band(g256, Weight(kIq2, 4096, 5376, 2), false, s);
    band(g256, Weight(kIq2, 2560, 1024, 3), false, s);
    band(g256, Weight(kIq2, 1024, 1536, 4), false, s);
    band(g32, Weight(kQ8, 1024, 4096, 5), false, s);
    band(g32, Weight(kQ8, 4096, 1024, 6), false, s);
    band(g32, Weight(kQ8, 4608, 4096, 7), false, s);
    band(l32, Weight(kQ8, 8192, 4096, 8), true, s);
    prefill(g256, Weight(kIq2, 5376, 4096, 1), s);
    prefill(g256, Weight(kIq2, 2560, 1024, 3), s);
    moe(m256, g256, 1024, 2560, s);
    moe(m256, g256, 2560, 1024, s);
    /* DeepSeek-V4.1-Flash's routed gate_up at decode (288 tile blocks: one row of them walks the
     * experts), and a short N (64: four rows do). */
    moe_rank(m256, g256, 4608, 5120, s);
    moe_rank(m256, g256, 1024, 2560, s);
    moe_rank(m256, g256, 5120, 2304, s);   /* nine blocks a row: DeepSeek V4's down */
    moe(m256, g256, 64, 512, s, 1000, true);   /* a wave fills several words of the experts' bits */
}

/* IQ3_XXS has no WMMA form: gemm_nt_ggml's rows are the decode kernel's at every M of the band, and
 * the routed decode kernel (gg_md_kernel) has to write the same bits for a routed row whatever the
 * launch holds beside it: one token, a verify pass, the 288 sorted rows it takes at most, a slot
 * dropped, an expert with Inf and NaN scales (there a NaN for the gemm's NaN, see moe).
 * DeepSeek-V4.1-Flash's routed projections, gate_up (160 units a row) and down (72), and a short
 * row. */
TEST(ggml_iq3_xxs_device_rows_match_the_dequant_and_a_routed_row_is_the_gemm_s) {
    if (rad_use_card_for(KernelPlugin::kernel_path("libr4d").c_str()) < 0) SKIP("no card libr4d runs on");
    KernelPlugin lib;
    lib.open_named_or_throw("libr4d", false);
    auto* g256 = lib.row_or_throw("gemm_nt_ggml_qk256_gemv");
    auto* m256 = lib.row_or_throw("moe_gemm_ggml_qk256_gemv");
    RadStreamGuard s;
    band(g256, Weight(kIq3, 4608, 5120, 9), false, s);
    band(g256, Weight(kIq3, 5120, 2304, 10), false, s);
    moe(m256, g256, 5120, 2304, s, 64, false, kIq3);
    moe(m256, g256, 5120, 2304, s, 64, true, kIq3);
    moe(m256, g256, 64, 512, s, 1000, true, kIq3);
    moe_rank(m256, g256, 4608, 5120, s, kIq3);
    moe_rank(m256, g256, 5120, 2304, s, kIq3);
}

RAD_TEST_MAIN()
