#!/usr/bin/env python3
"""mkgdpgolden.py [MODELDIR] > tests/gdp_golden.h -- goldens for the gated DeltaProduct ops
(gdp_update, gdp_chunk) in tests/ref_test.cpp.

The reference is the sequential per-token loop of NemoChonk's GDP mixer (Mistral's vLLM fork,
`NS/test_gdp_kernels.py:60-81` and `ML5/gdp.py:122-147`, transcribed as the port target in the
NemoChonk spec's gdp.md §4 and §6), written here in torch float32:

    g    = -exp(A_log) * softplus(a + dt_bias)        (torch softplus: identity above 20)
    S   *= exp(g)                                     (once per token: Householder step 0 only)
    for j in 0..n-1:                                  (n = 3 Householder steps, in order)
        k^ = k_j / sqrt(|k_j|^2 + 1e-6);  beta = sigmoid(b_j)
        S += beta * (v_j - S k^) k^T
    o    = S (q / sqrt(|q|^2 + 1e-6) * scale)

Inputs are not stored: both sides draw them from one generator (splitmix64, the top 24 bits as a
uniform in [0, 1), mapped to [lo, hi) in float32 and rounded to bf16 by round-to-nearest-even),
so the header holds only the shapes, the gates' constants and the expected outputs. The C++ half
of the generator is gdp_draw() in tests/ref_test.cpp; the draw order is q, k, v, a, b, then the
initial states, all row-major in the operand layouts below.

    q [T, H, Dk]   k [T, H, n, Dk]   v [T, H, n, Dv]   a [T, H]   b [T, H, n]
    state [S, H, Dv, Dk]   o [T, H, Dv]

Case B takes A_log and dt_bias of heads 3 and 5 of layer 0 of the real checkpoint when MODELDIR
is given (a slow-decaying head and one whose decay underflows to zero every token); without it,
the values printed below are used, which are those weights' values.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

MASK = (1 << 64) - 1


class Draw:
    def __init__(self, seed):
        self.x = seed & MASK

    def next(self):
        self.x = (self.x + 0x9E3779B97F4A7C15) & MASK
        z = self.x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def uniform(self, n, lo, hi):
        out = np.empty(n, dtype=np.float32)
        lo32, span = np.float32(lo), np.float32(hi) - np.float32(lo)
        for i in range(n):
            u = np.float32(self.next() >> 40) * np.float32(2.0 ** -24)
            out[i] = bf16(np.float32(lo32 + np.float32(u * span)))
        return out


def bf16(x):
    """float32 -> nearest bf16 (ties to even), returned as float32. Inputs are finite."""
    b = np.array([x], dtype=np.float32).view(np.uint32)[0]
    b = (int(b) + 0x7FFF + ((int(b) >> 16) & 1)) & 0xFFFF0000
    return np.array([b], dtype=np.uint32).view(np.float32)[0]


def reference(q, k, v, a, b, alog, dtb, s0, scale, dtype):
    """Sequential GDP over one sequence. Returns o [T, H, Dv] and the final state [H, Dv, Dk]."""
    q, k, v, a, b = (torch.as_tensor(x).to(dtype) for x in (q, k, v, a, b))
    alog, dtb, S = (torch.as_tensor(x).to(dtype) for x in (alog, dtb, s0))
    S = S.clone()
    T, H, n, _ = k.shape
    o = torch.empty(T, H, v.shape[-1], dtype=dtype)
    eps = 1e-6
    for t in range(T):
        g = -torch.exp(alog) * F.softplus(a[t] + dtb)          # [H]
        S = S * torch.exp(g)[:, None, None]
        for j in range(n):
            kk = k[t, :, j]
            kk = kk / torch.sqrt((kk * kk).sum(-1, keepdim=True) + eps)
            beta = torch.sigmoid(b[t, :, j])
            u = v[t, :, j] - torch.einsum("hvk,hk->hv", S, kk)
            S = S + beta[:, None, None] * u[:, :, None] * kk[:, None, :]
        qq = q[t] / torch.sqrt((q[t] * q[t]).sum(-1, keepdim=True) + eps) * scale
        o[t] = torch.einsum("hvk,hk->hv", S, qq)
    return o, S


def case(name, seed, H, Dk, Dv, n, lens, alog, dtb, init):
    T = sum(lens)
    d = Draw(seed)
    q = d.uniform(T * H * Dk, -1, 1).reshape(T, H, Dk)
    k = d.uniform(T * H * n * Dk, -1, 1).reshape(T, H, n, Dk)
    v = d.uniform(T * H * n * Dv, -1, 1).reshape(T, H, n, Dv)
    a = d.uniform(T * H, -3, 3).reshape(T, H)
    b = d.uniform(T * H * n, -3, 3).reshape(T, H, n)
    s0 = d.uniform(len(lens) * H * Dv * Dk, -0.5, 0.5).reshape(len(lens), H, Dv, Dk)
    scale = Dk ** -0.5
    outs, states, worst = [], [], 0.0
    t0 = 0
    for si, L in enumerate(lens):
        start = s0[si] if init[si] else np.zeros_like(s0[si])
        sl = slice(t0, t0 + L)
        o32, S32 = reference(q[sl], k[sl], v[sl], a[sl], b[sl], alog, dtb, start, scale,
                             torch.float32)
        o64, S64 = reference(q[sl], k[sl], v[sl], a[sl], b[sl], alog, dtb, start, scale,
                             torch.float64)
        worst = max(worst, float((o32.double() - o64).abs().max()),
                    float((S32.double() - S64).abs().max()))
        outs.append(o32)
        states.append(S32)
        t0 += L
    o = torch.cat(outs).flatten().tolist()
    st = torch.stack(states).flatten().tolist()
    L = []
    L.append(f"/* {name}: H {H}, Dk {Dk}, Dv {Dv}, n {n}, sequences {lens}, has_init {init}; "
             f"float32 against float64 max |diff| {worst:.3g}. */")
    L.append(f"static const GdpCase k{name} = {{ {seed}ull, {H}, {Dk}, {Dv}, {n}, {len(lens)}, "
             f"{{ {', '.join(str(x) for x in lens)} }}, {{ {', '.join(str(x) for x in init)} }} }};")
    L.append(f"static const float k{name}ALog[] = {{ {', '.join(repr(float(x)) + 'f' for x in alog)} }};")
    L.append(f"static const float k{name}DtBias[] = {{ {', '.join(repr(float(x)) + 'f' for x in dtb)} }};")
    for nm, vals in (("O", o), ("State", st)):
        L.append(f"static const float k{name}{nm}[] = {{")
        for i in range(0, len(vals), 8):
            L.append("    " + ", ".join("%.9gf" % x for x in vals[i:i + 8]) + ",")
        L.append("};")
    return L


def real_gates(model_dir):
    """A_log and dt_bias of layer 0, heads 3 and 5, as stored (bf16, exact in float32)."""
    from safetensors import safe_open
    idx = json.load(open(os.path.join(model_dir, "consolidated.safetensors.index.json")))
    out = []
    for key in ("layers.0.attention.decay.A_log", "layers.0.attention.decay.dt_bias"):
        with safe_open(os.path.join(model_dir, idx["weight_map"][key]), "pt") as f:
            t = f.get_tensor(key).float()
        out.append([float(t[3]), float(t[5])])
    return out


def main():
    alog_b, dtb_b = [-2.015625, 7.84375], [-4.09375, 3.515625]
    src = "the values layer 0 of the release holds"
    if len(sys.argv) > 1:
        alog_b, dtb_b = real_gates(sys.argv[1])
        src = "read from " + os.path.basename(os.path.normpath(sys.argv[1]))
    L = ["/* gdp_golden.h -- GENERATED by tests/gen/mkgdpgolden.py (torch %s); do not edit. */"
         % torch.__version__, "#pragma once", "#include <cstdint>", "",
         "struct GdpCase { uint64_t seed; int H, Dk, Dv, n, S; int lens[4]; int init[4]; };", ""]
    # A: small heads, two sequences (one from zero, one from a drawn state); the second runs 90
    # Householder steps, so a 64-step chunk boundary falls inside a token (64 % 3 == 1).
    L += case("GdpSmall", 0x6D70A11, 2, 16, 8, 3, [5, 30], [0.5, -1.0], [0.25, -0.75], [0, 1])
    L.append("")
    # B: the release's head shape, 24 tokens = 72 steps, with real gates (%s).
    L.append(f"/* GdpFull's A_log and dt_bias: heads 3 and 5 of layer 0, {src}. */")
    L += case("GdpFull", 0x6D70B22, 2, 128, 64, 3, [24], alog_b, dtb_b, [1])
    print("\n".join(L))


if __name__ == "__main__":
    main()
