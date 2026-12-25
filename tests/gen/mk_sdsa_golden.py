"""mk_sdsa_golden.py OUT.h -- goldens for tests/ref_test.cpp's NemoChonk sparse-attention cases
(`sdsa_*`), every number from the PyTorch reference of nemochonk-ref/spec/attention.md §7 (run in
a venv with torch and numpy; no model weights are read).

One `*` layer after its projections: the fused q|k|v row (16 query heads of 256, one K head, one V
head), the indexer query (4 heads of 128) and the indexer's [k (128) | weights (4)] row, all bf16,
plus the k_norm gain and bias. From those §7 computes

  * the indexer key: LayerNorm in f32 (eps 1e-6), rounded to bf16, FP8 round trip at one
    power-of-two scale a token;
  * the indexer query: FP8 round trip at one scale per (token, head);
  * the score Σ_h relu(q̂·k̂) · w_h / sqrt(512) over keys 0..pos, and the top 2048 (every causal
    key when pos + 1 <= 2048);
  * the attention over the selected K and V, either as stored (a bf16 cache) or FP8 round tripped
    per 128 (the 528-byte row), with f32 logits / 16, bf16-rounded p in the numerator and the f32
    sum of p as the denominator.

Two cases over the same data: `short` (6 tokens, every row a query: dense causal) and `long` (2100
tokens in the cache, the last 3 queried: real top-2048 selection). The input element i of a buffer
is ref_test's sdsa_val(seed, i, amp), a 32-bit hash both sides compute.

    /home/patrick/.venvs/nemochonk/bin/python tests/gen/mk_sdsa_golden.py tests/sdsa_golden.h
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

M32 = np.uint64(0xFFFFFFFF)
HEADS, D, IH, ID, TOPK = 16, 256, 4, 128, 2048
QKV = HEADS * D + 2 * D  # 4608
LONG_N, LONG_T = 2100, 3
SHORT_N = 6
SAMPLE = 4  # every 4th output column is embedded


def sdsa_val(seed, n, amp):
    """Elements 0..n-1 of a buffer: ref_test.cpp's sdsa_val, as bf16-rounded float32."""
    i = np.arange(n, dtype=np.uint64)
    h = (i * np.uint64(2654435761) + np.uint64(seed) * np.uint64(0x9E3779B1) +
         np.uint64(0x7F4A7C15)) & M32
    h ^= h >> np.uint64(16)
    h = (h * np.uint64(0x85EBCA6B)) & M32
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(0xC2B2AE35)) & M32
    h ^= h >> np.uint64(16)
    v = (h % np.uint64(2001)).astype(np.int64) - 1000
    f = (v.astype(np.float32) / np.float32(1000.0)) * np.float32(amp)
    return torch.from_numpy(f).bfloat16()


def ceil_pow2(x):
    b = x.contiguous().view(torch.int32)
    return ((b + 0x7FFFFF) & 0x7F800000).view(torch.float32)


def fp8_roundtrip(x, group):
    g = x.float().view(*x.shape[:-1], -1, group)
    s = ceil_pow2(g.abs().amax(-1, keepdim=True) / 448.0)
    inv = torch.where(s == 0, torch.zeros_like(s), 1.0 / s)
    qv = (g * inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (qv * s).view(x.shape), s.squeeze(-1)


def inputs(n):
    # The query 4x the keys (a power of two, exact in bf16) so the softmax is peaked: logits with a
    # spread of a few nats, not an average of 2048 values that hides the attention's arithmetic.
    qkv = sdsa_val(1, n * QKV, 1.5).view(n, QKV).float()
    qkv[:, :HEADS * D] *= 4.0
    qkv = qkv.bfloat16()
    # Each (token, head) of the indexer query at its own power of two, 2^((t + h) % 5 - 2), so the
    # per-head scales differ; a power of two scales a bf16 exactly.
    iq = sdsa_val(2, n * IH * ID, 2.0).view(n, IH, ID).float()
    t = torch.arange(n).view(n, 1, 1)
    h = torch.arange(IH).view(1, IH, 1)
    iq = (iq * torch.pow(2.0, ((t + h) % 5 - 2).float())).bfloat16()
    kw = sdsa_val(3, n * (ID + IH), 1.5).view(n, ID + IH)
    knw = (1.0 + sdsa_val(4, ID, 0.25).float()).bfloat16()
    knb = sdsa_val(5, ID, 0.1)
    return qkv, iq, kw, knw, knb


def layer(n, rows):
    """§7 for the rows `rows` (positions) of an n-token request."""
    qkv, iq, kw, knw, knb = inputs(n)
    q = qkv[:, :HEADS * D].view(n, HEADS, D)
    k, v = qkv[:, HEADS * D:HEADS * D + D], qkv[:, HEADS * D + D:]
    ik = F.layer_norm(kw[:, :ID].float(), (ID,), knw.float(), knb.float(), eps=1e-6).bfloat16()
    w = kw[:, ID:].float()
    ik_hat, ks = fp8_roundtrip(ik, ID)
    iq_hat, qs = fp8_roundtrip(iq, ID)
    wscale = 128 ** -0.5 * 4 ** -0.5
    k8, _ = fp8_roundtrip(k, 128)
    v8, _ = fp8_roundtrip(v, 128)
    outs = {"bf16": [], "fp8": []}
    excluded, scores = [], []
    for t in rows:
        nk = t + 1
        s = (torch.relu(torch.einsum("hd,nd->hn", iq_hat[t], ik_hat[:nk])) *
             (w[t] * wscale)[:, None]).sum(0)
        scores.append(s)
        sel = torch.arange(nk) if nk <= TOPK else s.topk(TOPK).indices
        keep = torch.zeros(nk, dtype=torch.bool)
        keep[sel] = True
        excluded.append(torch.nonzero(~keep).flatten().tolist())
        for name, (kc, vc) in (("bf16", (k.float(), v.float())), ("fp8", (k8, v8))):
            Ks, Vs = kc[sel], vc[sel]
            logits = (q[t].float() @ Ks.T) * 256 ** -0.5
            p = torch.exp(logits - logits.amax(-1, keepdim=True))
            o = (p.bfloat16().float() @ Vs) / p.sum(-1, keepdim=True)
            outs[name].append(o.bfloat16().float())
    return dict(ks=ks, qs=qs[list(rows)], outs=outs, excluded=excluded, scores=scores,
                ik_codes=(ik.float() / ks.view(-1, 1)).clamp(-448, 448).to(torch.float8_e4m3fn))


def log2s(s):
    out = []
    for x in s.flatten().tolist():
        assert x > 0 and np.log2(x) == int(np.log2(x)), x
        out.append(int(np.log2(x)))
    return out


def arr(f, ctype, name, vals, fmt, per=12):
    f.write("static const %s %s[%d] = {\n" % (ctype, name, len(vals)))
    for i in range(0, len(vals), per):
        f.write("    " + ", ".join(fmt % x for x in vals[i:i + per]) + ",\n")
    f.write("};\n")


def main():
    out = open(sys.argv[1], "w")
    out.write("/* Generated by tests/gen/mk_sdsa_golden.py from the PyTorch reference of\n"
              " * nemochonk-ref/spec/attention.md §7 (torch %s). Do not edit. */\n"
              "#pragma once\n#include <cstdint>\n\n" % torch.__version__)
    out.write("enum { kSdsaLongN = %d, kSdsaLongT = %d, kSdsaShortN = %d, kSdsaSample = %d };\n\n"
              % (LONG_N, LONG_T, SHORT_N, SAMPLE))
    lg = layer(LONG_N, range(LONG_N - LONG_T, LONG_N))
    sh = layer(SHORT_N, range(SHORT_N))
    # Indexer scales as exponents, the first two keys' FP8 codes.
    arr(out, "int8_t", "kSdsaKScaleLog2", log2s(lg["ks"]), "%d", 24)
    arr(out, "int8_t", "kSdsaLongQScaleLog2", log2s(lg["qs"]), "%d", 24)
    arr(out, "uint8_t", "kSdsaKCodes2", lg["ik_codes"][:2].view(torch.uint8).flatten().tolist(),
        "%d", 24)
    # The first 8 scores of every long row.
    arr(out, "float", "kSdsaLongScore8",
        [x for s in lg["scores"] for x in s[:8].tolist()], "%.9g", 8)
    for r, ex in enumerate(lg["excluded"]):
        arr(out, "int32_t", "kSdsaLongExcluded%d" % r, ex, "%d", 16)
    for case, res in (("Long", lg), ("Short", sh)):
        for name in ("bf16", "fp8"):
            o = torch.stack(res["outs"][name])[:, :, ::SAMPLE]
            arr(out, "float", "kSdsa%sOut_%s" % (case, name), o.flatten().tolist(), "%.9g", 8)
    out.close()


if __name__ == "__main__":
    main()
