#!/usr/bin/env python3
"""Golden for NemoChonk's latent shortcut MoE, run op by op in libref
(tests/ref_test.cpp, op_mistrallarge5_latent_moe_chain_matches_torch).

Offline helper (CPU torch + numpy). Writes tests/mistrallarge5_moe_golden.h.

The sublayer is nemochonk-ref spec moe.md §4 at a toy geometry, with the numerics Radiance serves
(the ML5 SM100 serving path, §4.3): MXFP4 experts (E2M1 codes, the even element in the low nibble,
an E8M0 per 32 of K, §6.1) against MXFP8 activations (per-32 E4M3 under a power-of-two scale,
§6.2), the routing weight applied after the second GEMM, the routed clamp rounded to bf16 before
squaring and the shared one not (§3). Every input -- activations, BF16 weights, MXFP4 bytes, E8M0
scales -- is drawn from the 32-bit LCG both sides run (ref_test.cpp's lcg32), so the header holds
only the outputs.

  router   logits = f32(shortcut) @ f32(gate)^T; s = sigmoid; top-k of s + bias (ties: lower id);
           w = s_k / sum * routed_scale                                         (§4.2)
  latent   z = bf16(shortcut @ down^T); zq = mxfp8(z)
  experts  h = bf16(zq @ W1_e^T); a = bf16(relu(bf16(c tanh(h / c)))^2); aq = mxfp8(a);
           y = bf16(aq @ W2_e^T); r = bf16(sum_k w_k y_k)                       (§4.3)
  norm     rn = bf16(r * rsqrt(mean(r^2) + eps) * g)                            (§3, one rounding)
  up       routed = bf16(rn @ up^T)
  shared   s = bf16(bf16(relu(c tanh(bf16(in @ sw1^T) / c))^2) @ sw2^T)         (§4.4)
  combine  out = bf16(routed + s)                                               (§4.5)
"""
import os
import sys

import numpy as np
import torch

T, H, L, F, S, E, K = 4, 64, 32, 64, 64, 8, 2
SEED = 20261217
ROUTED_SCALE = np.float32(3.16)
CLAMP = 16.0
EPS = 1e-5

LUT = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)


class Lcg:
    def __init__(self, s):
        self.s = s & 0xFFFFFFFF

    def next(self):
        self.s = (self.s * 1664525 + 1013904223) & 0xFFFFFFFF
        return self.s

    def uni(self, r):
        """(2u - 1) * r in f32, u = (x >> 8) / 2^24: exact for a power-of-two r."""
        u = np.float32(self.next() >> 8) * np.float32(1.0 / 16777216.0)
        return np.float32((u * np.float32(2) - np.float32(1)) * np.float32(r))


def bf16(a):
    return torch.as_tensor(np.asarray(a, np.float32)).to(torch.bfloat16).float().numpy()


def draw_bf16(g, shape, r):
    return bf16(np.array([g.uni(r) for _ in range(int(np.prod(shape)))], np.float32).reshape(shape))


def mxfp8(x):
    """quant_act_fp8 ue8m0 at group 32: scale = 2^ceil(log2(amax * f32(1/448))) by the exponent
    bits (FLT_MIN floor), 1 for an all-zero group; codes e4m3(clamp(x / scale, +-448))."""
    x = np.asarray(x, np.float32)
    rows, n = x.shape
    q = np.zeros_like(x)
    sc = np.zeros((rows, n // 32), np.float32)
    for r in range(rows):
        for gi in range(n // 32):
            blk = x[r, gi * 32:(gi + 1) * 32]
            amax = np.float32(np.max(np.abs(blk)))
            if amax > 0:
                raw = np.float32(amax * np.float32(1.0 / 448.0))
                raw = max(raw, np.float32(1.17549435e-38))
                bits = int(np.array([raw], np.float32).view(np.uint32)[0])
                e = (bits & 0x7F800000) + (0x800000 if bits & 0x7FFFFF else 0)
                e = min(e, 0x7F000000)
                s = np.array([e], np.uint32).view(np.float32)[0]
            else:
                s = np.float32(1.0)
            c = np.clip(blk * (np.float32(1.0) / s), -448, 448).astype(np.float32)
            q[r, gi * 32:(gi + 1) * 32] = torch.as_tensor(c).to(torch.float8_e4m3fn).float().numpy()
            sc[r, gi] = s
    return q, sc


def mxfp4_dequant(codes, scales, n, k):
    """codes: [n, k/2] bytes, element 2j in the low nibble (§6.1); scales [n, k/32] E8M0."""
    lo = LUT[codes & 0x0F]
    hi = LUT[codes >> 4]
    v = np.empty((n, k), np.float32)
    v[:, 0::2] = lo
    v[:, 1::2] = hi
    return v * np.exp2(scales.astype(np.float32) - 127.0).repeat(32, axis=1)


def group_gemm(aq, asc, w, k):
    """sum over 32-groups of (codes . dequantised weight) times the activation scale, f64 -> bf16."""
    acc = np.zeros((aq.shape[0], w.shape[0]), np.float64)
    for gi in range(k // 32):
        sl = slice(gi * 32, (gi + 1) * 32)
        acc += (aq[:, sl].astype(np.float64) @ w[:, sl].astype(np.float64).T) * asc[:, gi:gi + 1]
    return bf16(acc.astype(np.float32))


def main():
    g = Lcg(SEED)
    sc_in = draw_bf16(g, (T, H), 2.0)
    ffn_in = draw_bf16(g, (T, H), 2.0)
    gate = draw_bf16(g, (E, H), 0.25)
    bias = np.array([g.uni(0.0625) for _ in range(E)], np.float32)
    down = draw_bf16(g, (L, H), 0.25)
    w1c = np.array([g.next() >> 24 for _ in range(E * F * L // 2)], np.uint8).reshape(E, F, L // 2)
    w1s = np.array([122 + ((g.next() >> 24) & 3) for _ in range(E * F * L // 32)],
                   np.uint8).reshape(E, F, L // 32)
    w2c = np.array([g.next() >> 24 for _ in range(E * L * F // 2)], np.uint8).reshape(E, L, F // 2)
    w2s = np.array([121 + ((g.next() >> 24) & 3) for _ in range(E * L * F // 32)],
                   np.uint8).reshape(E, L, F // 32)
    lnw = bf16(np.array([np.float32(1) + g.uni(0.25) for _ in range(L)], np.float32))
    up = draw_bf16(g, (H, L), 0.25)
    sw1 = draw_bf16(g, (S, H), 1.0)
    sw2 = draw_bf16(g, (H, S), 0.125)

    # router (§4.2)
    logits = (torch.tensor(sc_in) @ torch.tensor(gate).T).numpy().astype(np.float32)
    scores = (np.float32(1) / (np.float32(1) + np.exp(-logits))).astype(np.float32)
    keys = scores + bias
    ids = np.zeros((T, K), np.int32)
    ew = np.zeros((T, K), np.float32)
    for t in range(T):
        order = sorted(range(E), key=lambda e: (-keys[t, e], e))[:K]
        ids[t] = order
        ch = scores[t, order]
        ssum = np.float32(0)
        for v in ch:
            ssum = np.float32(ssum + v)
        ew[t] = (ch / np.float32(ssum + np.float32(1e-20))) * ROUTED_SCALE

    # latent and experts (§4.3)
    z = bf16(sc_in.astype(np.float64) @ down.astype(np.float64).T)
    zq, zs = mxfp8(z)
    r = np.zeros((T, L), np.float32)
    hstat = []
    for t in range(T):
        acc = np.zeros(L, np.float32)
        for k in range(K):
            e = ids[t, k]
            w1 = mxfp4_dequant(w1c[e], w1s[e], F, L)
            w2 = mxfp4_dequant(w2c[e], w2s[e], L, F)
            h = group_gemm(zq[t:t + 1], zs[t:t + 1], w1, L)
            hstat.append(h)
            tt = bf16(np.float32(CLAMP) * np.tanh(h / np.float32(CLAMP)))
            a = bf16(np.maximum(tt, 0) ** 2)
            aq, asc = mxfp8(a)
            y = group_gemm(aq, asc, w2, F)[0]
            acc = (acc + ew[t, k] * y).astype(np.float32)
        r[t] = bf16(acc)
    ms = (r.astype(np.float64) ** 2).mean(axis=1, keepdims=True)
    rn = bf16(r / np.sqrt(ms + EPS) * lnw)
    routed = bf16(rn.astype(np.float64) @ up.astype(np.float64).T)

    # shared expert (§4.4) and combine (§4.5)
    hs = bf16(ffn_in.astype(np.float64) @ sw1.astype(np.float64).T)
    as_ = bf16(np.maximum(np.float32(CLAMP) * np.tanh(hs / np.float32(CLAMP)), 0) ** 2)
    sout = bf16(as_.astype(np.float64) @ sw2.astype(np.float64).T)
    out = bf16(routed + sout)
    clamped = int(np.sum(np.abs(hs) > 8))
    hh = np.abs(np.concatenate(hstat).ravel())
    print(f"routed h: max {hh.max():.3g}, past 8: {int((hh > 8).sum())} of {hh.size}")

    def bits(a):
        return torch.as_tensor(np.asarray(a, np.float32)).to(torch.bfloat16).view(torch.int16) \
            .numpy().astype(np.uint16).ravel().tolist()

    def arr(name, typ, vals, per=12):
        rows = [", ".join(vals[i:i + per]) for i in range(0, len(vals), per)]
        return f"static const {typ} {name}[] = {{\n    " + ",\n    ".join(rows) + " };\n"

    hdr = [
        "/* mistrallarge5_moe_golden.h -- generated by tests/gen/mk_mistrallarge5_moe_golden.py; do not edit.",
        " * NemoChonk's latent shortcut MoE at a toy geometry (see the generator for the math). */",
        "#pragma once",
        "#include <cstdint>",
        "namespace mistrallarge5_golden {",
        f"constexpr int64_t kT = {T}, kH = {H}, kL = {L}, kF = {F}, kS = {S}, kE = {E}, kK = {K};",
        f"constexpr uint32_t kSeed = {SEED}u;",
        f"/* shared-expert pre-activations past 8 (where the clamp bends): {clamped} */",
        arr("kIds", "int32_t", [str(int(v)) for v in ids.ravel()]),
        arr("kEw", "float", [f"{float(v):.9g}f" for v in ew.ravel()], 6),
        arr("kLatent", "uint16_t", [f"0x{v:04x}" for v in bits(r)]),
        arr("kRouted", "uint16_t", [f"0x{v:04x}" for v in bits(routed)]),
        arr("kShared", "uint16_t", [f"0x{v:04x}" for v in bits(sout)]),
        arr("kOut", "uint16_t", [f"0x{v:04x}" for v in bits(out)]),
        "}  /* namespace mistrallarge5_golden */",
        "",
    ]
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "mistrallarge5_moe_golden.h")
    with open(path, "w") as f:
        f.write("\n".join(hdr))
    print(f"wrote {path}; ids {ids.ravel().tolist()}; |r| max {np.abs(r).max():.3g}; "
          f"shared |h| > 8: {clamped}")


if __name__ == "__main__":
    main()
