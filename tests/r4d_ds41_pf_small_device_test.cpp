/* r4d_ds41_pf_small_device_test.cpp -- DS41 prefill small-kernel timings and exactness.
 *
 * Step 1 (measurement): times the six DS41 per-chunk kernels on the card at M = 1, 6, 4096,
 * 8192 with the geometries seen in the profiled 50,741-token cold read:
 *   mhc_mix, mhc_post_collapse_rmsnorm, gemm_nt_f32, had_quant_act_i8g,
 *   rope_rows_roundtrip, swiglu_clamped.
 * Routed-expert shapes (swiglu n=2304, had_quant n=2304) run rows = M * top_k(6), as the profile's
 * gate_up activation path does.  Each line reports the mean and minimum HIP event time over
 * repeated back-to-back launches after warmup.
 *
 * Usage: r4d_ds41_pf_small_device_test <libr4d.so> <libgeneric.so> [--only op]
 */
#pragma STDC FP_CONTRACT OFF
#include "rad_abi.h"
#include "rad_plugin.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using Fn = int (*)(const RadArgs*, RadStream);
using ScratchFn = int64_t (*)(const RadArgs*);
using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::pf64;
using rad_devtest::pint;
using rad_devtest::pstr;
using rad_devtest::tens;

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uni(float amp) {
        const uint32_t u = (uint32_t)(next() >> 40);
        return ((float)u * (1.0f / 16777216.0f) * 2.0f - 1.0f) * amp;
    }
};

uint16_t bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    const uint32_t r = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)((u + r) >> 16);
}

std::vector<uint16_t> bf_vec(size_t n, uint64_t seed, float amp) {
    Rng r(seed);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = bf(r.uni(amp));
    return v;
}

std::vector<float> f_vec(size_t n, uint64_t seed, float amp) {
    Rng r(seed);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = r.uni(amp);
    return v;
}

/* Time `fn` (returning the ABI rc) after warmup; events wrap each launch and all are collected
 * once so the launches run back-to-back on the stream. */
template <class Launch>
void time_case(const char* name, long rows, int reps, Launch fn) {
    for (int i = 0; i < 2; ++i) {
        const int rc = fn();
        if (rc != RAD_OK) {
            std::printf("FAIL %s rows=%ld warmup rc=%d\n", name, rows, rc);
            std::exit(1);
        }
    }
    hipcheck(hipDeviceSynchronize());
    std::vector<hipEvent_t> e0((size_t)reps), e1((size_t)reps);
    for (int i = 0; i < reps; ++i) {
        hipcheck(hipEventCreate(&e0[(size_t)i]));
        hipcheck(hipEventCreate(&e1[(size_t)i]));
    }
    for (int i = 0; i < reps; ++i) {
        hipcheck(hipEventRecord(e0[(size_t)i], nullptr));
        const int rc = fn();
        hipcheck(hipEventRecord(e1[(size_t)i], nullptr));
        if (rc != RAD_OK) {
            std::printf("FAIL %s rows=%ld rc=%d\n", name, rows, rc);
            std::exit(1);
        }
    }
    hipcheck(hipDeviceSynchronize());
    double sum = 0.0, best = 1e30;
    for (int i = 0; i < reps; ++i) {
        float ms = 0.0f;
        hipcheck(hipEventElapsedTime(&ms, e0[(size_t)i], e1[(size_t)i]));
        sum += (double)ms;
        best = std::min(best, (double)ms);
        hipcheck(hipEventDestroy(e0[(size_t)i]));
        hipcheck(hipEventDestroy(e1[(size_t)i]));
    }
    std::printf("TIME %-48s rows=%-6ld reps=%-2d mean_ms=%9.4f min_ms=%9.4f\n", name, rows, reps,
                sum / reps, best);
    std::fflush(stdout);
}

int reps_for(long rows) { return rows <= 64 ? 50 : 10; }

int g_exact_fail = 0;

// on = the shipped default (variable unset); off = RADIANCE_DS41_PF_SMALL=0.
void set_pf_small(bool on) {
    if (on) {
        ::unsetenv("RADIANCE_DS41_PF_SMALL");
    } else if (::setenv("RADIANCE_DS41_PF_SMALL", "0", 1) != 0) {
        std::fprintf(stderr, "setenv RADIANCE_DS41_PF_SMALL failed\n");
        std::exit(2);
    }
}

void exact_rc(const char* name, long rows, int rc_old, int rc_new) {
    const bool ok = rc_old == 0 && rc_new == 0;
    std::printf("EXACT %-52s rows=%-5ld rc old=%d new=%d %s\n", name, rows, rc_old, rc_new,
                ok ? "PASS" : "FAIL");
    if (!ok) g_exact_fail = 1;
    std::fflush(stdout);
}

void exact_bytes(const char* name, long rows, const char* tensor, const void* old_p,
                 const void* new_p, size_t bytes) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    hipcheck(hipMemcpy(ha.data(), old_p, bytes, hipMemcpyDeviceToHost), "exact old copy");
    hipcheck(hipMemcpy(hb.data(), new_p, bytes, hipMemcpyDeviceToHost), "exact new copy");
    const bool same = std::memcmp(ha.data(), hb.data(), bytes) == 0;
    std::printf("EXACT %-52s rows=%-5ld %-8s bytes=%-10zu %s\n", name, rows, tensor, bytes,
                same ? "PASS" : "FAIL");
    if (!same) {
        g_exact_fail = 1;
        for (size_t i = 0; i < bytes; ++i)
            if (ha[i] != hb[i]) {
                std::printf("  first diff at byte %zu: old=%02x new=%02x\n", i, ha[i], hb[i]);
                break;
            }
    }
    std::fflush(stdout);
}

void run_mhc_mix(Fn fn, ScratchFn scratch_fn) {
    const long n = 5120, hc = 4, width = hc * n, mix = hc * (hc + 2), chunks = width / 1024;
    const float eps = 1e-20f, hc_eps = 1e-6f;
    const int iters = 20;
    for (long M : { 1L, 6L, 4096L, 8192L }) {
        Device<uint16_t> dh(bf_vec((size_t)M * width, 0x101 + (uint64_t)M, 1.5f));
        Device<float> dfn(f_vec((size_t)mix * width, 0x202 + (uint64_t)M, 0.02f));
        Device<float> dsc(std::vector<float>{ 0.1f, 0.1f, 0.1f });
        Device<float> dbs(f_vec((size_t)mix, 0x303 + (uint64_t)M, 0.5f));
        Device<float> dpre(std::vector<float>((size_t)M * hc, 0.0f));
        Device<float> dpost(std::vector<float>((size_t)M * hc, 0.0f));
        Device<float> dcomb(std::vector<float>((size_t)M * hc * hc, 0.0f));
        RadParam ps[] = { pint("n", n), pint("hc", hc), pint("iterations", iters),
                          pf64("eps", (double)eps), pf64("hc_eps", (double)hc_eps),
                          pint("chain", 1) };
        RadTensor ts[7] = {
            tens(dh.p, RAD_BF16, { M, width }, { width, 1 }),
            tens(dfn.p, RAD_F32, { mix, width }, { width, 1 }),
            tens(dsc.p, RAD_F32, { 3 }, { 1 }),
            tens(dbs.p, RAD_F32, { mix }, { 1 }),
            tens(dpre.p, RAD_F32, { M, hc }, { hc, 1 }),
            tens(dpost.p, RAD_F32, { M, hc }, { hc, 1 }),
            tens(dcomb.p, RAD_F32, { M, hc * hc }, { hc * hc, 1 }),
        };
        RadArgs qa{};
        qa.t = ts; qa.n_t = 7; qa.p = ps; qa.n_p = 6;
        const int64_t sc = scratch_fn ? scratch_fn(&qa) : 0;
        void* dscratch = nullptr;
        if (sc > 0) hipcheck(hipMalloc(&dscratch, (size_t)sc), "mhc scratch");
        RadArgs a = qa;
        a.scratch = dscratch;
        a.scratch_bytes = sc;
        char base[96], nm[112];
        std::snprintf(base, sizeof base, "mhc_mix n=5120 hc=4 width=20480");
        std::snprintf(nm, sizeof nm, "%s old", base);
        set_pf_small(false);
        time_case(nm, M, reps_for(M), [&] { return fn(&a, nullptr); });
        std::snprintf(nm, sizeof nm, "%s new", base);
        set_pf_small(true);
        time_case(nm, M, reps_for(M), [&] { return fn(&a, nullptr); });
        set_pf_small(false);
        Device<float> dpre_b(std::vector<float>((size_t)M * hc, 0.0f));
        Device<float> dpost_b(std::vector<float>((size_t)M * hc, 0.0f));
        Device<float> dcomb_b(std::vector<float>((size_t)M * hc * hc, 0.0f));
        RadTensor tsb[7];
        std::memcpy(tsb, ts, sizeof ts);
        tsb[4].data = dpre_b.p; tsb[5].data = dpost_b.p; tsb[6].data = dcomb_b.p;
        RadArgs b = a; b.t = tsb;
        set_pf_small(false);
        const int rc_old = fn(&a, nullptr);
        set_pf_small(true);
        const int rc_new = fn(&b, nullptr);
        hipcheck(hipDeviceSynchronize(), "sync mhc exact");
        set_pf_small(false);
        exact_rc(base, M, rc_old, rc_new);
        exact_bytes(base, M, "pre", dpre.p, dpre_b.p, (size_t)M * hc * sizeof(float));
        exact_bytes(base, M, "post", dpost.p, dpost_b.p, (size_t)M * hc * sizeof(float));
        exact_bytes(base, M, "comb", dcomb.p, dcomb_b.p, (size_t)M * hc * hc * sizeof(float));
        if (dscratch) hipcheck(hipFree(dscratch));
        (void)chunks;
    }
}

void run_post_collapse(Fn fn) {
    const long n = 5120, hc = 4;
    const float eps = 1e-20f;
    for (long M : { 1L, 6L, 4096L, 8192L }) {
        Device<uint16_t> dxi(bf_vec((size_t)M * n, 0x404 + (uint64_t)M, 1.5f));
        Device<uint16_t> dh(bf_vec((size_t)M * hc * n, 0x505 + (uint64_t)M, 1.5f));
        Device<float> dpost(f_vec((size_t)M * hc, 0x606 + (uint64_t)M, 0.5f));
        Device<float> dcomb(f_vec((size_t)M * hc * hc, 0x707 + (uint64_t)M, 0.25f));
        Device<uint16_t> dout(std::vector<uint16_t>((size_t)M * hc * n, 0));
        Device<float> dpre(f_vec((size_t)M * hc, 0x808 + (uint64_t)M, 0.5f));
        Device<uint16_t> dx(std::vector<uint16_t>((size_t)M * n, 0));
        std::vector<float> hw((size_t)n);
        for (size_t i = 0; i < (size_t)n; ++i) hw[i] = 1.0f + 0.1f * (float)(i % 7);
        Device<float> dw(hw);
        Device<uint16_t> dy(std::vector<uint16_t>((size_t)M * n, 0));
        RadParam ps[] = { pint("n", n), pint("hc", hc), pf64("eps", (double)eps),
                          pf64("wadd", 0.0), pf64("mult", 1.0), pint("chain", 1) };
        RadTensor ts[9] = {
            tens(dxi.p, RAD_BF16, { M, n }, { n, 1 }),
            tens(dh.p, RAD_BF16, { M, hc * n }, { hc * n, 1 }),
            tens(dpost.p, RAD_F32, { M, hc }, { hc, 1 }),
            tens(dcomb.p, RAD_F32, { M, hc * hc }, { hc * hc, 1 }),
            tens(dout.p, RAD_BF16, { M, hc * n }, { hc * n, 1 }),
            tens(dpre.p, RAD_F32, { M, hc }, { hc, 1 }),
            tens(dx.p, RAD_BF16, { M, n }, { n, 1 }),
            tens(dw.p, RAD_F32, { n }, { 1 }),
            tens(dy.p, RAD_BF16, { M, n }, { n, 1 }),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 9; a.p = ps; a.n_p = 6;
        char base[96], nm[112];
        std::snprintf(base, sizeof base, "mhc_post_collapse_rmsnorm n=5120 hc=4");
        std::snprintf(nm, sizeof nm, "%s old", base);
        set_pf_small(false);
        time_case(nm, M, reps_for(M), [&] { return fn(&a, nullptr); });
        std::snprintf(nm, sizeof nm, "%s new", base);
        set_pf_small(true);
        time_case(nm, M, reps_for(M), [&] { return fn(&a, nullptr); });
        set_pf_small(false);
        Device<uint16_t> dout_b(std::vector<uint16_t>((size_t)M * hc * n, 0));
        Device<uint16_t> dx_b(std::vector<uint16_t>((size_t)M * n, 0));
        Device<uint16_t> dy_b(std::vector<uint16_t>((size_t)M * n, 0));
        RadTensor tsb[9];
        std::memcpy(tsb, ts, sizeof ts);
        tsb[4].data = dout_b.p; tsb[6].data = dx_b.p; tsb[8].data = dy_b.p;
        RadArgs b = a; b.t = tsb;
        set_pf_small(false);
        const int rc_old = fn(&a, nullptr);
        set_pf_small(true);
        const int rc_new = fn(&b, nullptr);
        hipcheck(hipDeviceSynchronize(), "sync post exact");
        set_pf_small(false);
        exact_rc(base, M, rc_old, rc_new);
        exact_bytes(base, M, "out", dout.p, dout_b.p, (size_t)M * hc * n * sizeof(uint16_t));
        exact_bytes(base, M, "x", dx.p, dx_b.p, (size_t)M * n * sizeof(uint16_t));
        exact_bytes(base, M, "y", dy.p, dy_b.p, (size_t)M * n * sizeof(uint16_t));
    }
}

void run_gemm(Fn fn, int N, int K, bool w_bf16, const char* label) {
    for (long M : { 1L, 6L, 4096L, 8192L }) {
        Device<uint16_t> dx(bf_vec((size_t)M * K, 0xa0a + (uint64_t)M + (uint64_t)N, 1.0f));
        Device<uint16_t> dw_bf(w_bf16 ? bf_vec((size_t)N * K, 0xb0b + (uint64_t)N, 1.0f)
                                      : std::vector<uint16_t>{ 0 });
        Device<float> dw_f(!w_bf16 ? f_vec((size_t)N * K, 0xb0b + (uint64_t)N, 1.0f)
                                   : std::vector<float>{ 0.0f });
        Device<float> dy(std::vector<float>((size_t)M * N, 0.0f));
        RadParam ps[] = { pint("N", N), pint("K", K), pstr("w_dtype", w_bf16 ? "bf16" : "f32"),
                          pint("chain", 1) };
        RadTensor ts[3] = {
            tens(dx.p, RAD_BF16, { M, K }, { K, 1 }),
            tens(w_bf16 ? (void*)dw_bf.p : (void*)dw_f.p, w_bf16 ? RAD_BF16 : RAD_F32, { N, K },
                 { K, 1 }),
            tens(dy.p, RAD_F32, { M, N }, { N, 1 }),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 4;
        char base[96], nm[112];
        std::snprintf(base, sizeof base, "gemm_nt_f32 %s", label);
        std::snprintf(nm, sizeof nm, "%s old", base);
        set_pf_small(false);
        time_case(nm, M, reps_for(M), [&] { return fn(&a, nullptr); });
        std::snprintf(nm, sizeof nm, "%s new", base);
        set_pf_small(true);
        time_case(nm, M, reps_for(M), [&] { return fn(&a, nullptr); });
        set_pf_small(false);
        Device<float> dy_b(std::vector<float>((size_t)M * N, 0.0f));
        RadTensor tsb[3];
        std::memcpy(tsb, ts, sizeof ts);
        tsb[2].data = dy_b.p;
        RadArgs b = a; b.t = tsb;
        set_pf_small(false);
        const int rc_old = fn(&a, nullptr);
        set_pf_small(true);
        const int rc_new = fn(&b, nullptr);
        hipcheck(hipDeviceSynchronize(), "sync gemm exact");
        set_pf_small(false);
        exact_rc(base, M, rc_old, rc_new);
        exact_bytes(base, M, "y", dy.p, dy_b.p, (size_t)M * N * sizeof(float));
    }
}

void run_had_quant(Fn fn, int n, int rows_mul, const char* label) {
    const int group = 128, nkb = n / group;
    for (long M : { 1L, 6L, 4096L, 8192L }) {
        const long rows = M * rows_mul;
        Device<uint16_t> dx(bf_vec((size_t)rows * n, 0xc0c + (uint64_t)M + (uint64_t)n, 1.5f));
        Device<int8_t> dq(std::vector<int8_t>((size_t)rows * n, 0));
        Device<float> ds(std::vector<float>((size_t)rows * nkb, 0.0f));
        RadParam ps[] = { pint("group", group), pint("chain", 1) };
        RadTensor ts[3] = {
            tens(dx.p, RAD_BF16, { rows, n }, { n, 1 }),
            tens(dq.p, RAD_I8, { rows, n }, { n, 1 }),
            tens(ds.p, RAD_F32, { rows, nkb }, { nkb, 1 }),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 2;
        char base[96], nm[112];
        std::snprintf(base, sizeof base, "had_quant_act_i8g %s", label);
        std::snprintf(nm, sizeof nm, "%s old", base);
        set_pf_small(false);
        time_case(nm, rows, reps_for(rows), [&] { return fn(&a, nullptr); });
        std::snprintf(nm, sizeof nm, "%s new", base);
        set_pf_small(true);
        time_case(nm, rows, reps_for(rows), [&] { return fn(&a, nullptr); });
        set_pf_small(false);
        Device<int8_t> dq_b(std::vector<int8_t>((size_t)rows * n, 0));
        Device<float> ds_b(std::vector<float>((size_t)rows * nkb, 0.0f));
        RadTensor tsb[3];
        std::memcpy(tsb, ts, sizeof ts);
        tsb[1].data = dq_b.p; tsb[2].data = ds_b.p;
        RadArgs b = a; b.t = tsb;
        set_pf_small(false);
        const int rc_old = fn(&a, nullptr);
        set_pf_small(true);
        const int rc_new = fn(&b, nullptr);
        hipcheck(hipDeviceSynchronize(), "sync had_quant exact");
        set_pf_small(false);
        exact_rc(base, rows, rc_old, rc_new);
        exact_bytes(base, rows, "q", dq.p, dq_b.p, (size_t)rows * n * sizeof(int8_t));
        exact_bytes(base, rows, "scales", ds.p, ds_b.p, (size_t)rows * nkb * sizeof(float));
    }
}

void run_rope(Fn fn, int nh, int hd, int rot, int off, int inv, int block, const char* fmt,
              const char* scale, const char* label) {
    const long n = (long)nh * hd;
    for (long M : { 1L, 6L, 4096L, 8192L }) {
        const long tab = std::max<long>(M, 64);
        Device<uint16_t> dx(bf_vec((size_t)M * n, 0xd0d + (uint64_t)M + (uint64_t)nh, 1.5f));
        Device<float> dcs(f_vec((size_t)tab * rot, 0xe0e + (uint64_t)nh + (uint64_t)M, 1.0f));
        std::vector<int32_t> pos((size_t)M);
        for (long m = 0; m < M; ++m) pos[(size_t)m] = (int32_t)(m % tab);
        Device<int32_t> dpos(pos);
        RadParam ps[] = { pint("n_head", nh), pint("head_dim", hd), pint("rot", rot),
                          pint("off", off), pint("inverse", inv), pstr("mode", "gptj"),
                          pint("block", block), pstr("format", fmt), pstr("scale", scale),
                          pint("chain", 1) };
        RadTensor ts[3] = {
            tens(dx.p, RAD_BF16, { M, n }, { n, 1 }),
            tens(dcs.p, RAD_F32, { tab, rot }, { rot, 1 }),
            tens(dpos.p, RAD_I32, { M }, { 1 }),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 10;
        char base[120], nm[136];
        std::snprintf(base, sizeof base, "rope_rows_roundtrip %s", label);
        std::snprintf(nm, sizeof nm, "%s old", base);
        set_pf_small(false);
        time_case(nm, M, reps_for(M), [&] { return fn(&a, nullptr); });
        std::snprintf(nm, sizeof nm, "%s new", base);
        set_pf_small(true);
        time_case(nm, M, reps_for(M), [&] { return fn(&a, nullptr); });
        set_pf_small(false);
        Device<uint16_t> dx_b(std::vector<uint16_t>((size_t)M * n, 0));
        const size_t xbytes = (size_t)M * n * sizeof(uint16_t);
        hipcheck(hipMemcpy(dx_b.p, dx.p, xbytes, hipMemcpyDeviceToDevice), "rope exact copy");
        RadTensor tsb[3];
        std::memcpy(tsb, ts, sizeof ts);
        tsb[0].data = dx_b.p;
        RadArgs b = a; b.t = tsb;
        set_pf_small(false);
        const int rc_old = fn(&a, nullptr);
        set_pf_small(true);
        const int rc_new = fn(&b, nullptr);
        hipcheck(hipDeviceSynchronize(), "sync rope exact");
        set_pf_small(false);
        exact_rc(base, M, rc_old, rc_new);
        exact_bytes(base, M, "x", dx.p, dx_b.p, xbytes);
    }
}

void run_swiglu(Fn fn, int n, int rows_mul, const char* label) {
    for (long M : { 1L, 6L, 4096L, 8192L }) {
        const long rows = M * rows_mul;
        Device<uint16_t> dgu(bf_vec((size_t)rows * 2 * n, 0xf0f + (uint64_t)M + (uint64_t)n, 8.0f));
        Device<uint16_t> dy(std::vector<uint16_t>((size_t)rows * n, 0));
        RadParam ps[] = { pint("n", n), pf64("limit", 10.0), pint("chain", 1) };
        RadTensor ts[2] = {
            tens(dgu.p, RAD_BF16, { rows, 2 * n }, { 2 * n, 1 }),
            tens(dy.p, RAD_BF16, { rows, n }, { n, 1 }),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 2; a.p = ps; a.n_p = 3;
        char base[96], nm[112];
        std::snprintf(base, sizeof base, "swiglu_clamped %s", label);
        std::snprintf(nm, sizeof nm, "%s old", base);
        set_pf_small(false);
        time_case(nm, rows, reps_for(rows), [&] { return fn(&a, nullptr); });
        std::snprintf(nm, sizeof nm, "%s new", base);
        set_pf_small(true);
        time_case(nm, rows, reps_for(rows), [&] { return fn(&a, nullptr); });
        set_pf_small(false);
        Device<uint16_t> dy_b(std::vector<uint16_t>((size_t)rows * n, 0));
        RadTensor tsb[2];
        std::memcpy(tsb, ts, sizeof ts);
        tsb[1].data = dy_b.p;
        RadArgs b = a; b.t = tsb;
        set_pf_small(false);
        const int rc_old = fn(&a, nullptr);
        set_pf_small(true);
        const int rc_new = fn(&b, nullptr);
        hipcheck(hipDeviceSynchronize(), "sync swiglu exact");
        set_pf_small(false);
        exact_rc(base, rows, rc_old, rc_new);
        exact_bytes(base, rows, "y", dy.p, dy_b.p, (size_t)rows * n * sizeof(uint16_t));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <libr4d.so> <libgeneric.so> [--only op]\n", argv[0]);
        return 2;
    }
    const int skip = rad_devtest::require_hip_device(argv[1]);
    if (skip) return skip;
    KernelPlugin r4d, gen;
    if (!r4d.open_raw(argv[1]) || !gen.open_raw(argv[2])) {
        std::fprintf(stderr, "dlopen: %s\n", dlerror());
        return 1;
    }
    const char* only = nullptr;
    for (int i = 3; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], "--only")) only = argv[i + 1];
    auto want = [&](const char* op) { return !only || !std::strcmp(only, op); };

    auto f_mix = r4d.sym<Fn>("r4d_rad_mhc_mix");
    auto sc_mix = r4d.sym<ScratchFn>("r4d_rad_mhc_mix_scratch");
    auto f_post = r4d.sym<Fn>("r4d_rad_mhc_post_collapse_rmsnorm");
    auto f_gemm = gen.sym<Fn>("gen_rad_gemm_nt_f32");
    auto f_hq = r4d.sym<Fn>("r4d_rad_had_quant_act_i8g");
    auto f_rope = r4d.sym<Fn>("r4d_rad_rope_rows_roundtrip");
    auto f_swi = gen.sym<Fn>("gen_rad_swiglu_clamped");
    if (!f_mix || !sc_mix || !f_post || !f_gemm || !f_hq || !f_rope || !f_swi) {
        std::fprintf(stderr, "missing ABI entry\n");
        return 1;
    }

    if (want("mhc_mix")) run_mhc_mix(f_mix, sc_mix);
    if (want("mhc_post_collapse_rmsnorm")) run_post_collapse(f_post);
    if (want("gemm_nt_f32")) {
        run_gemm(f_gemm, 1024, 5120, true, "N=1024 K=5120 bf16");
        run_gemm(f_gemm, 96, 5120, true, "N=96 K=5120 bf16");
        run_gemm(f_gemm, 96, 5120, false, "N=96 K=5120 f32");
        run_gemm(f_gemm, 1024, 5120, false, "N=1024 K=5120 f32");
    }
    if (want("had_quant_act_i8g")) {
        run_had_quant(f_hq, 5120, 1, "n=5120");
        run_had_quant(f_hq, 4096, 1, "n=4096");
        run_had_quant(f_hq, 2304, 6, "n=2304 rows=M*6");
        run_had_quant(f_hq, 2048, 1, "n=2048");
        run_had_quant(f_hq, 1280, 1, "n=1280");
        run_had_quant(f_hq, 768, 1, "n=768");
        run_had_quant(f_hq, 6144, 1, "n=6144");
        run_had_quant(f_hq, 512, 1, "n=512");
    }
    if (want("rope_rows_roundtrip")) {
        run_rope(f_rope, 16, 512, 64, 448, 1, 32, "fp8_e4m3", "ue8m0", "nh16 hd512 fp8");
        run_rope(f_rope, 32, 128, 64, 64, 0, 32, "fp4_e2m1", "ue8m0", "nh32 hd128 fp4");
        run_rope(f_rope, 1, 512, 64, 448, 0, 16, "fp4_e2m1", "e4m3", "nh1 hd512 fp4 b16");
    }
    if (want("swiglu_clamped")) {
        run_swiglu(f_swi, 2304, 6, "n=2304 rows=M*6");
        run_swiglu(f_swi, 768, 1, "n=768");
    }
    set_pf_small(false);
    if (g_exact_fail) {
        std::printf("EXACT FAILURES PRESENT\n");
        return 1;
    }
    std::printf("ALL EXACT PASS\n");
    return 0;
}
