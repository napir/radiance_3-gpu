#!/usr/bin/env python3
"""Golden vectors for `relu2_clamped` (tests/ref_test.cpp, op_relu2_clamped_matches_torch).

Offline helper (CPU torch). Prints a C++ fragment: bf16 inputs and the two bf16 outputs of
Mistral's clamped ReLU^2 at c = 16 (NemoChonk's squared_relu_tanh_clamp_scale):

  fused  -- ML5/mlp.py:17-35 (dense and shared expert): relu(c * tanh(x.float() / c))^2, one
            bf16 rounding at the end (the Triton kernel multiplies by 1/c; for c = 16 that is
            the same as dividing).
  routed -- ML5/moe.py:195-199 (routed experts' reference): t = (c * tanh(x.float() / c)).bf16(),
            then relu(t).square() in bf16.

The inputs are bf16 GEMM outputs: a spread over [-64, 64], values around the clamp's knee, tiny
magnitudes, zeros of both signs.
"""
import torch

C = 16.0


def fused(x):
    t = C * torch.tanh(x.float() / C)
    return torch.relu(t).square().to(torch.bfloat16)


def routed(x):
    t = (C * torch.tanh(x.float() / C)).to(x.dtype)
    return torch.relu(t).square()


def bits(t):
    return [int(v) & 0xFFFF for v in t.view(torch.int16).tolist()]


def main():
    g = torch.Generator().manual_seed(20261217)
    vals = [0.0, -0.0, 1e-3, -1e-3, 0.5, 1.0, 3.0, 7.5, 12.0, 15.0, 16.0, 17.0, 20.0, 24.0,
            31.5, 40.0, 64.0, -16.0, -64.0, 2.0 ** -20, 13.875, 9.4375]
    rnd = (torch.rand(42, generator=g) * 128 - 64).tolist()
    rnd += (torch.randn(32, generator=g) * 6).tolist()
    x = torch.tensor(vals + rnd, dtype=torch.float32).to(torch.bfloat16)
    yf, yr = fused(x), routed(x)
    assert yr.dtype == torch.bfloat16
    diff = int((yf.view(torch.int16) != yr.view(torch.int16)).sum())
    print(f"/* {x.numel()} inputs; the two forms differ in {diff} outputs. */")
    for name, t in (("kIn", x), ("kFused", yf), ("kRouted", yr)):
        b = bits(t)
        rows = [", ".join(f"0x{v:04x}" for v in b[i:i + 10]) for i in range(0, len(b), 10)]
        print(f"static const uint16_t {name}[] = {{\n    " + ",\n    ".join(rows) + " };")


if __name__ == "__main__":
    main()
