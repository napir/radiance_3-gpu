/* Indexer microbenchmark at NemoChonk's geometry (4 heads x 128, window 0, top 2048): libr4d's
 * dsa_token_score_fp8 and dsa_token_select_i32 timed separately on the card, over N keys and M
 * query rows. Prints time per call, ns per scored token, key bytes/s and the useful MAC rate, and
 * a checksum of the selected slots so two builds can be compared for an identical selection.
 *
 *   usage: dsa_indexer_bench libr4d.so [N,...] [M,...] [new]
 *
 * Rows see the causal range pos+1 ~ N. Keys are random with power-of-two scales. Exits 77 when no
 * gfx12 card is visible. */
#include "rad_abi.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using rad_devtest::hipcheck;
using rad_devtest::pint;
using rad_devtest::pstr;

constexpr int64_t BS = 16, TOPK = 2048, IDX_H = 4, IDX_D = 128, CROW = IDX_D + 4;

RadTensor tensor(void* p, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.stride[i] = st;
        st *= shape[i];
    }
    return t;
}

int run(const RadKernelInfo* k, std::vector<RadTensor> t, std::vector<RadParam> p) {
    RadArgs a{};
    a.t = t.data();
    a.n_t = (int)t.size();
    a.p = p.data();
    a.n_p = (int)p.size();
    return k->launch(&a, nullptr);
}

struct Timer {
    hipEvent_t a, b;
    Timer() { hipcheck(hipEventCreate(&a)); hipcheck(hipEventCreate(&b)); }
    ~Timer() { (void)hipEventDestroy(a); (void)hipEventDestroy(b); }
    template <class F> double us(F&& f, int iters) {
        f();
        hipcheck(hipDeviceSynchronize());
        hipcheck(hipEventRecord(a, nullptr));
        for (int i = 0; i < iters; ++i) f();
        hipcheck(hipEventRecord(b, nullptr));
        hipcheck(hipEventSynchronize(b));
        float ms = 0;
        hipcheck(hipEventElapsedTime(&ms, a, b));
        return 1000.0 * ms / iters;
    }
};

template <class T> T* dev_upload(const std::vector<T>& h) {
    T* d = nullptr;
    hipcheck(hipMalloc(&d, h.size() * sizeof(T) + 16), "malloc");
    hipcheck(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "h2d");
    return d;
}

/* FNV-1a over the selected slots plus a strided sample of the scores: equal across builds iff the
 * selection (and the sampled scores) are. */
uint64_t checksum(const std::vector<int32_t>& slots, const std::vector<int32_t>& len,
                  const std::vector<float>& sc, size_t stride) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint32_t v) { h = (h ^ v) * 1099511628211ull; };
    for (int32_t v : slots) mix((uint32_t)v);
    for (int32_t v : len) mix((uint32_t)v);
    for (size_t i = 0; i < sc.size(); i += stride) mix(*(const uint32_t*)&sc[i]);
    return h;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s libr4d.so [N,...] [M,...] [new]\n", argv[0]);
        return 2;
    }
    if (int skip = rad_devtest::require_hip_device(argv[1])) return skip;
    KernelPlugin r4d;
    if (!r4d.open(argv[1])) {
        std::fprintf(stderr, "dlopen: %s\n", dlerror());
        return 1;
    }
    /* the generic rows, or with `new` the NemoChonk rows (4 heads, top 2048 at window 0) */
    const bool nemo = argc > 4 && !std::strcmp(argv[4], "new");
    const bool ragged = std::getenv("BENCH_RAGGED") != nullptr;
    const char* ref_path = std::getenv("BENCH_REF");
    KernelPlugin ref;
    const RadKernelInfo* ref_score = nullptr;
    const RadKernelInfo* ref_select = nullptr;
    if (ref_path) {
        if (!ref.open(ref_path)) { std::fprintf(stderr, "dlopen libref: %s\n", dlerror()); return 1; }
        ref_score = ref.row("ref_dsa_token_score");
        ref_select = ref.row("ref_dsa_token_select");
        if (!ref_score || !ref_select) { std::fprintf(stderr, "libref rows missing\n"); return 1; }
    }
    const RadKernelInfo* gs = r4d.row(nemo ? "dsa_token_score_fp8_h4" : "dsa_token_score_fp8");
    const RadKernelInfo* gl = r4d.row(nemo ? "dsa_token_select_nemo_i32" : "dsa_token_select_i32");
    if (!gs || !gl) {
        std::fprintf(stderr, "rows missing\n");
        return 1;
    }

    auto parse = [](const char* s, std::vector<int64_t>& out) {
        std::stringstream ss(s);
        std::string tok;
        while (std::getline(ss, tok, ',')) out.push_back(std::atoll(tok.c_str()));
    };
    std::vector<int64_t> Ns = { 32768, 131072, 524288, 1048576 }, Ms = { 1, 3, 24, 2048 };
    if (argc > 2) { Ns.clear(); parse(argv[2], Ns); }
    if (argc > 3) { Ms.clear(); parse(argv[3], Ms); }

    std::printf("rows: %s, %s\n", gs->name, gl->name);
    std::printf("%9s %6s | %10s %9s %8s %8s | %10s %9s %8s | %s\n", "N", "M", "score_us",
                "ns/key", "GB/s", "GMAC/s", "select_us", "ns/key", "GB/s", "checksum");
    std::mt19937 rng(20261217);
    for (int64_t N : Ns) {
        rng.seed((uint32_t)(20261217u + (uint32_t)N));   /* data depends on (N, M) only */
        if (N % BS) { std::printf("%9lld: N must be a multiple of %lld\n", (long long)N, (long long)BS); continue; }
        const int64_t pages = N / BS + 1, blocks = N / BS;
        /* keys: E4M3 codes in [-amp, amp] with power-of-two scales, one page table row */
        std::vector<uint8_t> cache((size_t)(pages * BS * CROW), 0);
        for (int64_t s = 0; s < pages * BS; ++s) {
            uint8_t* p = cache.data() + s * CROW;
            for (int64_t d = 0; d < IDX_D; ++d) {
                const float u = ((float)(rng() >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
                p[d] = rad_f32_to_fp8e4m3(u * 100.0f);
            }
            const float sc = std::ldexp(1.0f, -(int)(s % 5) - 6);
            std::memcpy(p + IDX_D, &sc, 4);
        }
        uint8_t* dc = dev_upload(cache);

        for (int64_t M : Ms) {
            if (M * N > (1ll << 31)) continue;  /* the f32 score buffer stays under 8 GiB */
            rng.seed((uint32_t)(20261217u + (uint32_t)N * 7u + (uint32_t)M));
            /* ragged: every row is its own sequence with its own page table, else one sequence */
            const int64_t nseq = ragged ? M : 1;
            std::vector<int32_t> bt((size_t)(nseq * blocks));
            for (int64_t s_ = 0; s_ < nseq; ++s_)
                for (int64_t b = 0; b < blocks; ++b)
                    bt[(size_t)(s_ * blocks + b)] = (int32_t)((b * 7 + 3 + s_ * 11) % pages);
            int32_t* dbt = dev_upload(bt);
            std::vector<uint8_t> q((size_t)(M * IDX_H * IDX_D));
            for (auto& v : q) {
                const float u = ((float)(rng() >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
                v = rad_f32_to_fp8e4m3(u * 100.0f);
            }
            std::vector<float> qs((size_t)(M * IDX_H), std::ldexp(1.0f, -6));
            std::vector<float> gate((size_t)(M * IDX_H), 0.5f);
            std::vector<int32_t> pos((size_t)M), cu((size_t)nseq + 1);
            for (int64_t s_ = 0; s_ <= nseq; ++s_) cu[(size_t)s_] = (int32_t)(ragged ? s_ : (s_ ? M : 0));
            for (int64_t r = 0; r < M; ++r) pos[(size_t)r] = (int32_t)(N - M + r);
            uint8_t* dq = (uint8_t*)dev_upload(q);
            float* dqs = dev_upload(qs);
            float* dg = dev_upload(gate);
            int32_t* dp = dev_upload(pos);
            int32_t* dcu = dev_upload(cu);
            float* dsc = nullptr;
            hipcheck(hipMalloc(&dsc, (size_t)(M * N) * sizeof(float)), "malloc scores");
            int32_t* dsl = nullptr;
            int32_t* dln = nullptr;
            hipcheck(hipMalloc(&dsl, (size_t)(M * TOPK) * sizeof(int32_t)), "malloc slots");
            hipcheck(hipMalloc(&dln, (size_t)M * sizeof(int32_t)), "malloc length");

            const std::vector<RadParam> sps = { pint("M", M), pint("n", IDX_D), pint("heads", IDX_H),
                                                pint("window", 0), pint("block_size", BS),
                                                pint("seqs", nseq), pstr("dtype", "fp8_e4m3") };
            auto score = [&] {
                return run(gs,
                           { tensor(dq, RAD_F8E4M3, { M * IDX_H, IDX_D }),
                             tensor(dqs, RAD_F32, { M * IDX_H, 1 }),
                             tensor(dg, RAD_F32, { M, IDX_H }), tensor(dc, RAD_U8, { pages, 1, BS, CROW }),
                             tensor(dbt, RAD_I32, { nseq, blocks }), tensor(dp, RAD_I32, { M }),
                             tensor(dcu, RAD_I32, { nseq + 1 }), tensor(dsc, RAD_F32, { M, N }), RadTensor{} },
                           sps);
            };
            const std::vector<RadParam> lps = { pint("M", M), pint("topk", TOPK), pint("window", 0),
                                                pint("block_size", BS), pint("seqs", nseq) };
            /* the select row's scratch (per-row state and chunk histograms), when it asks for some */
            std::vector<RadTensor> lt = { tensor(dsc, RAD_F32, { M, N }), tensor(dbt, RAD_I32, { nseq, blocks }),
                                          tensor(dp, RAD_I32, { M }), tensor(dcu, RAD_I32, { nseq + 1 }),
                                          tensor(dsl, RAD_I32, { M, TOPK }), tensor(dln, RAD_I32, { M }) };
            int64_t sbytes = 0;
            void* dscr = nullptr;
            {
                RadArgs a0{};
                a0.t = lt.data(); a0.n_t = (int)lt.size();
                a0.p = const_cast<RadParam*>(lps.data()); a0.n_p = (int)lps.size();
                if (gl->scratch) sbytes = gl->scratch(&a0);
            }
            if (sbytes > 0) hipcheck(hipMalloc(&dscr, (size_t)sbytes), "malloc select scratch");
            auto select = [&] {
                RadArgs a{};
                a.t = lt.data(); a.n_t = (int)lt.size();
                a.p = const_cast<RadParam*>(lps.data()); a.n_p = (int)lps.size();
                a.scratch = dscr; a.scratch_bytes = sbytes;
                return gl->launch(&a, nullptr);
            };

            const int rs = score();
            const int rl = (rs == RAD_OK) ? select() : rs;
            hipcheck(hipDeviceSynchronize(), "sync");
            if (rs != RAD_OK || rl != RAD_OK) {
                std::printf("%9lld %6lld | launch failed (score %d select %d)\n", (long long)N,
                            (long long)M, rs, rl);
                continue;
            }
            /* iterations so each measurement runs for about 0.3 s */
            Timer tm;
            const double s_us0 = tm.us([&] { score(); }, 1);
            const int it_s = std::max(1, std::min(50, (int)(3e5 / std::max(s_us0, 1.0))));
            const double s_us = tm.us([&] { score(); }, it_s);
            const double l_us0 = tm.us([&] { select(); }, 1);
            const int it_l = std::max(1, std::min(50, (int)(3e5 / std::max(l_us0, 1.0))));
            const double l_us = tm.us([&] { select(); }, it_l);

            /* the score sample is only read back where the full buffer fits host memory */
            std::vector<float> sc(M * N <= (1ll << 26) ? (size_t)(M * N) : 0);
            std::vector<int32_t> sl((size_t)(M * TOPK)), ln((size_t)M);
            score();
            select();
            hipcheck(hipDeviceSynchronize(), "sync");
            if (!sc.empty())
                hipcheck(hipMemcpy(sc.data(), dsc, sc.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h");
            hipcheck(hipMemcpy(sl.data(), dsl, sl.size() * sizeof(int32_t), hipMemcpyDeviceToHost), "d2h");
            hipcheck(hipMemcpy(ln.data(), dln, ln.size() * sizeof(int32_t), hipMemcpyDeviceToHost), "d2h");
            const uint64_t ck = checksum(sl, ln, sc, 997);
            if (ref_path) {
                /* libref on the same host inputs: the full score sample and the slot list */
                std::vector<float> rsc((size_t)(M * N), 0.0f);
                std::vector<int32_t> rsl((size_t)(M * TOPK), 7), rln((size_t)M, 7);
                const std::vector<RadParam> rsp = sps;
                RadArgs ra{};
                std::vector<RadTensor> st = {
                    tensor(q.data(), RAD_F8E4M3, { M * IDX_H, IDX_D }), tensor(qs.data(), RAD_F32, { M * IDX_H, 1 }),
                    tensor(gate.data(), RAD_F32, { M, IDX_H }), tensor(cache.data(), RAD_U8, { pages, 1, BS, CROW }),
                    tensor(bt.data(), RAD_I32, { nseq, blocks }), tensor(pos.data(), RAD_I32, { M }),
                    tensor(cu.data(), RAD_I32, { nseq + 1 }), tensor(rsc.data(), RAD_F32, { M, N }), RadTensor{} };
                ra.t = st.data(); ra.n_t = (int)st.size(); ra.p = const_cast<RadParam*>(rsp.data()); ra.n_p = (int)rsp.size();
                const int orc = ref_score->launch(&ra, nullptr);
                std::vector<RadTensor> lt = {
                    tensor(rsc.data(), RAD_F32, { M, N }), tensor(bt.data(), RAD_I32, { nseq, blocks }),
                    tensor(pos.data(), RAD_I32, { M }), tensor(cu.data(), RAD_I32, { nseq + 1 }),
                    tensor(rsl.data(), RAD_I32, { M, TOPK }), tensor(rln.data(), RAD_I32, { M }) };
                RadArgs la{};
                la.t = lt.data(); la.n_t = (int)lt.size(); la.p = const_cast<RadParam*>(lps.data()); la.n_p = (int)lps.size();
                const int olc = ref_select->launch(&la, nullptr);
                size_t sdiff = 0, ldiff = 0, bad = 0;
                /* libref and the GPU may order the same selection differently: compare each row's
                 * slot set, sorted, and the lengths */
                for (int64_t r = 0; r < M; ++r) {
                    std::vector<int32_t> a(rsl.begin() + r * TOPK, rsl.begin() + (r + 1) * TOPK);
                    std::vector<int32_t> b(sl.begin() + r * TOPK, sl.begin() + (r + 1) * TOPK);
                    std::sort(a.begin(), a.end());
                    std::sort(b.begin(), b.end());
                    for (int64_t i = 0; i < TOPK; ++i) sdiff += a[(size_t)i] != b[(size_t)i];
                }
                for (size_t i = 0; i < rln.size(); ++i) ldiff += rln[i] != ln[i];
                for (size_t i = 0; i < sc.size(); ++i) {
                    const float w = rsc[i], a = sc[i];
                    if (std::isinf(w) || std::isinf(a)) { bad += !(std::isinf(w) && std::isinf(a) && std::signbit(w) == std::signbit(a)); continue; }
                    bad += std::fabs(a - w) > 1e-3 + 5e-3 * std::fabs(w);
                }
                std::printf("      libref: score rc %d, %zu score mismatches (sampled %zu), select rc %d, %zu slot / %zu length diffs\n",
                            orc, bad, sc.size(), olc, sdiff, ldiff);
            }

            const double toks = (double)M * (double)N;
            const double key_bytes = toks * CROW;               /* fp8 key + f32 scale per token */
            const double macs = toks * IDX_H * IDX_D;           /* useful MACs */
            std::printf("%9lld %6lld | %10.1f %9.3f %8.1f %8.1f | %10.1f %9.3f %8.1f | %016llx\n",
                        (long long)N, (long long)M, s_us, s_us * 1e3 / toks,
                        key_bytes / (s_us * 1e-6) / 1e9, macs / (s_us * 1e-6) / 1e9, l_us,
                        l_us * 1e3 / toks, toks * 4.0 / (l_us * 1e-6) / 1e9, (unsigned long long)ck);
            std::fflush(stdout);

            (void)hipFree(dq); (void)hipFree(dqs); (void)hipFree(dg); (void)hipFree(dp);
            (void)hipFree(dcu); (void)hipFree(dsc); (void)hipFree(dsl); (void)hipFree(dln);
            (void)hipFree(dbt);
            if (dscr) (void)hipFree(dscr);
        }
        (void)hipFree(dc);
    }
    return 0;
}
