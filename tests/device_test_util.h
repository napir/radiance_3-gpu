/* device_test_util.h -- shared HIP device buffer, tensor/param & plugin helpers for GPU tests. */
#ifndef RAD_TEST_DEVICE_TEST_UTIL_H
#define RAD_TEST_DEVICE_TEST_UTIL_H

#include "rad_abi.h"
#include "plugin_loader.h"

#include <hip/hip_runtime.h>
#ifdef __noinline__
#undef __noinline__
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace rad_devtest {

inline void hipcheck(hipError_t e, const char* what = nullptr) {
    if (e != hipSuccess) {
        if (what) std::fprintf(stderr, "HIP %s: %s\n", what, hipGetErrorString(e));
        else      std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
        std::exit(1);
    }
}

/* Returns 0 when a matching HIP device is available, or 77 to skip the test. */
inline int require_hip_device(const char* plugin_path = nullptr) {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
        std::printf("no card visible: skipped\n");
        return 77;
    }
    if (plugin_path) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
            if (std::strstr(plugin_path, "libhalo") && !std::strstr(prop.gcnArchName, "gfx1151")) {
                std::printf("card %s is not gfx1151: skipped\n", prop.gcnArchName);
                return 77;
            }
            if (std::strstr(plugin_path, "libr3d") && std::strncmp(prop.gcnArchName, "gfx110", 6) != 0) {
                std::printf("card %s is not gfx110x: skipped\n", prop.gcnArchName);
                return 77;
            }
            if (std::strstr(plugin_path, "libr4d") && std::strncmp(prop.gcnArchName, "gfx12", 5) != 0) {
                std::printf("card %s is not gfx12: skipped\n", prop.gcnArchName);
                return 77;
            }
        }
    }
    return 0;
}

inline bool open_r4d_and_ref(KernelPlugin& r4d, KernelPlugin& ref,
                             const char* r4d_path, const char* ref_path) {
    if (!r4d.open(r4d_path) || !ref.open(ref_path)) {
        std::fprintf(stderr, "dlopen: %s\n", dlerror());
        return false;
    }
    return true;
}

inline RadTensor tens(void* p, uint32_t dt, std::initializer_list<int64_t> shape,
                      std::initializer_list<int64_t> stride = {}) {
    RadTensor t{};
    t.data  = p;
    t.dtype = dt;
    t.rank  = (uint32_t)shape.size();
    size_t i = 0;
    for (int64_t d : shape) t.shape[i++] = d;
    if (stride.size() == shape.size()) {
        size_t j = 0;
        for (int64_t s : stride) t.stride[j++] = s;
    } else {
        int64_t acc = 1;
        for (int j = (int)t.rank - 1; j >= 0; --j) { t.stride[j] = acc; acc *= t.shape[j]; }
    }
    return t;
}

inline RadParam pint(const char* k, int64_t v)     { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
inline RadParam pstr(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }
inline RadParam pf64(const char* k, double v)      { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }

inline int launch(int (*fn)(const RadArgs*, RadStream), std::initializer_list<RadTensor> ts,
                  std::initializer_list<RadParam> ps, RadStream stream = nullptr) {
    std::vector<RadTensor> tv(ts);
    std::vector<RadParam>  pv(ps);
    RadArgs a{};
    a.t = tv.data(); a.n_t = (int)tv.size();
    a.p = pv.data(); a.n_p = (int)pv.size();
    return fn(&a, stream);
}

template <class T>
struct Device {
    T*     p = nullptr;
    size_t n = 0;
    explicit Device(const std::vector<T>& v) : n(v.size()) {
        hipcheck(hipMalloc(&p, n * sizeof(T) + 16), "malloc");
        if (n) hipcheck(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice), "h2d");
    }
    ~Device() { (void)hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    std::vector<T> get() const {
        std::vector<T> v(n);
        if (n) hipcheck(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "d2h");
        return v;
    }
};

}  /* namespace rad_devtest */

#endif  /* RAD_TEST_DEVICE_TEST_UTIL_H */
