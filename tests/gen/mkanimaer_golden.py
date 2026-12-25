#!/usr/bin/env python3
"""mkanimaer_golden -- generate tests/anima_er_golden.h for the anima sampler parity test.

The header carries two kinds of golden from the August 2026 ComfyUI checkout the user's known-good
images came from (v0.11.46), so the anima sampler parity cases in tests/ref_test.cpp can check
radiance's flow_sampler against them without a GPU. They are not of equal strength, and the header
says which is which: the schedule is computed by ComfyUI's own `beta_scheduler`, while the two
trajectories come from transcriptions of ComfyUI's inner loops (below), so a shared misreading of
those loops would not be caught:

  * the beta schedule for a few step counts -- radiance's gen::schedule_flow_beta must reproduce
    ComfyUI's beta_scheduler *exactly* (both reduce to rint(ppf*999) table indices, and the f32
    table entries are the same IEEE ops), so this comparison is bit-exact;
  * one er_sde and one euler_ancestral trajectory -- the update rule given *identical noise*. The
    noise is radiance's own Philox stream (tests/gen/animaer_noise_dump.cpp, compiled and run here)
    so the only difference left is f32 (radiance) against the f64 this script computes in; the test
    allows a small relative tolerance for that, which is far below any update-rule bug.

ComfyUI's inner loops are transcribed term for term from comfy/k_diffusion/sampling.py:
sample_er_sde (max_stage 3, s_noise 1) and sample_euler_ancestral_RF (eta 1, s_noise 1), with the
guidance taken as cfg_function does on the clean estimate (CONST.calculate_denoised = x - sigma*v,
guided as uncond + cfg*(cond - uncond)) and the first sigma offset by offset_first_sigma_for_snr.

Run with ComfyUI's venv (needs numpy + scipy):
    COMFY=/path/to/ComfyUI python3 \
        tests/gen/mkanimaer_golden.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

COMFY = os.environ.get("COMFY", "ComfyUI")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/gen/x.py -> repo root
sys.path.insert(0, os.path.join(COMFY))

import comfy.model_sampling as ms          # noqa: E402
import comfy.samplers as cs                # noqa: E402
from comfy.k_diffusion.sampling import offset_first_sigma_for_snr  # noqa: E402

# ---- the shared test case -------------------------------------------------------------
# All inputs are exact in f32 so radiance and this script start from the same values.
N_CH = 2          # n, channels
N_TOK = 2         # len, tokens per entry
N_STEPS = 4       # trajectory length (exercises er_sde stages 1, 2, 3 and the final step)
SEED_LO = 0x1234ABCD
SEED_HI = 0x5678EF01
CFG = 4.0
SHIFT = 3.0
MULT = 1.0
# x0, vc, vn are [len, n]; entry 0 (cond) moves lane 0, entry 1 (uncond, pair -2) is a velocity
# source only.
X0 = np.array([[0.5, -0.5], [0.25, 0.75]], dtype=np.float64)
VC = np.array([[1.0, -0.5], [0.25, 0.5]], dtype=np.float64)
VN = np.array([[-0.5, 0.25], [0.75, -0.25]], dtype=np.float64)
SCHED_STEPS = [2, 3, 4, 5, 8, 16, 30]


class AnimaSampling(ms.ModelSamplingDiscreteFlow, ms.CONST):
    """Anima's model_sampling: FLOW models compose ModelSamplingDiscreteFlow with CONST
    (comfy/model_base.py's `class ModelSampling(s, c)` with c = CONST), so the CONST branch of
    sigma_to_half_log_snr / offset_first_sigma_for_snr applies -- er_lambda = sigma/(1-sigma)."""
    pass


def noise_scaler(x):
    """ComfyUI's default_er_sde_noise_scaler: x * (exp(x ** 0.3) + 10)."""
    return x * (np.exp(x ** 0.3) + 10.0)


def dump_noise(seed_lo, seed_hi, n, length, steps):
    """Compile and run the Philox dumper; return noise[step][token, channel] (the f32 values
    radiance's flow_sampler draws, as f64)."""
    src = os.path.join(REPO, "tests", "gen", "animaer_noise_dump.cpp")
    with tempfile.TemporaryDirectory() as td:
        exe = os.path.join(td, "animaer_noise_dump")
        subprocess.run(["g++", "-O2", "-I", os.path.join(REPO, "abi"), src, "-o", exe], check=True)
        out = subprocess.run(
            [exe, hex(seed_lo), hex(seed_hi), str(n), str(length), str(steps)],
            check=True, capture_output=True, text=True).stdout
    vals = [float(line) for line in out.split()]
    assert len(vals) == steps * length * n, (len(vals), steps * length * n)
    return np.array(vals, dtype=np.float64).reshape(steps, length, n)


def er_sde_traj(sigmas, noise):
    """ComfyUI's sample_er_sde (max_stage 3, s_noise 1) with the guidance above, in f64."""
    x = X0.copy()
    old_denoised = None
    old_denoised_d = None
    point_indice = np.arange(0, 200, dtype=np.float64)
    per_step = []
    nsteps = len(sigmas) - 1
    for i in range(nsteps):
        s = float(sigmas[i])
        sn = float(sigmas[i + 1])
        # cfg_function on the clean estimate: CONST.calculate_denoised = x - sigma*v, then
        # uncond + cfg*(cond - uncond).
        denoised = (x - s * VN) + CFG * ((x - s * VC) - (x - s * VN))
        stage_used = min(3, i + 1)
        if sn == 0:
            x = denoised
        else:
            l0 = s / (1.0 - s)          # er_lambda_s  (CONST: sigma/(1-sigma))
            l1 = sn / (1.0 - sn)        # er_lambda_t
            alpha_s = s / l0
            alpha_t = sn / l1
            r_alpha = alpha_t / alpha_s
            r = noise_scaler(l1) / noise_scaler(l0)
            x = r_alpha * r * x + alpha_t * (1.0 - r) * denoised            # stage 1
            if stage_used >= 2:
                dt = l1 - l0
                lss = -dt / 200.0
                lambda_pos = l1 + point_indice * lss
                scaled_pos = noise_scaler(lambda_pos)
                s_sum = np.sum(1.0 / scaled_pos) * lss
                lm1 = (float(sigmas[i - 1]) / (1.0 - float(sigmas[i - 1]))) if i >= 1 else 0.0
                denoised_d = (denoised - old_denoised) / (l0 - lm1)
                x = x + alpha_t * (dt + s_sum * noise_scaler(l1)) * denoised_d  # stage 2
                if stage_used >= 3:
                    s_u = np.sum((lambda_pos - l0) / scaled_pos) * lss
                    lm2 = (float(sigmas[i - 2]) / (1.0 - float(sigmas[i - 2]))) if i >= 2 else 0.0
                    denoised_u = (denoised_d - old_denoised_d) / ((l0 - lm2) / 2.0)
                    x = x + alpha_t * ((dt ** 2) / 2.0 + s_u * noise_scaler(l1)) * denoised_u
                old_denoised_d = denoised_d
            q = l1 ** 2 - (l0 ** 2) * (r ** 2)
            sq = np.sqrt(q) if q > 0 else 0.0     # .sqrt().nan_to_num(nan=0.0)
            x = x + alpha_t * noise[i] * sq
        per_step.append(x.copy())
        old_denoised = denoised
    return per_step


def euler_anc_traj(sigmas, noise):
    """ComfyUI's sample_euler_ancestral_RF (eta 1, s_noise 1) with the guidance above, in f64."""
    x = X0.copy()
    per_step = []
    nsteps = len(sigmas) - 1
    for i in range(nsteps):
        s = float(sigmas[i])
        sn = float(sigmas[i + 1])
        denoised = (x - s * VN) + CFG * ((x - s * VC) - (x - s * VN))
        if sn == 0:
            x = denoised
        else:
            dr = 1.0 + (sn / s - 1.0) * 1.0
            sdown = sn * dr
            a_ip1 = 1.0 - sn
            a_down = 1.0 - sdown
            rc = np.sqrt(sn ** 2 - sdown ** 2 * a_ip1 ** 2 / a_down ** 2)
            ratio = sdown / s
            x1 = ratio * x + (1.0 - ratio) * denoised
            x = (a_ip1 / a_down) * x1 + noise[i] * rc
        per_step.append(x.copy())
    return per_step


def fmt(vals):
    out = []
    for v in vals:
        s = "%.9g" % float(v)
        # %.9g drops the decimal point on integral values (1.0 -> "1", 0.0 -> "0"), and "1f" is
        # not a valid C++ float literal (the f suffix binds to a user-defined operator). Restore
        # the point; non-integral values already carry one.
        if not any(c in s for c in ".eE"):
            s += ".0"
        out.append(s + "f")
    return ", ".join(out)


def main():
    msampling = AnimaSampling()
    msampling.set_parameters(shift=SHIFT, multiplier=MULT)

    # ---- schedules (exact) ----
    schedules = {}
    for nsteps in SCHED_STEPS:
        sig = cs.beta_scheduler(msampling, nsteps)
        schedules[nsteps] = [float(v) for v in sig]

    # ---- trajectories (update rule, identical noise) ----
    noise = dump_noise(SEED_LO, SEED_HI, N_CH, N_TOK, N_STEPS)
    raw_sig = [float(v) for v in cs.beta_scheduler(msampling, N_STEPS)]
    # er_sde offsets its first sigma (offset_first_sigma_for_snr inside sample_er_sde, as the
    # driver does for RAD_GEN_SAMPLER_ER_SDE); euler_ancestral steps the raw schedule -- its
    # ComfyUI sampler never calls offset_first_sigma_for_snr, and neither does the driver.
    er_sig = [float(v) for v in offset_first_sigma_for_snr(
        cs.beta_scheduler(msampling, N_STEPS), msampling)]
    er = er_sde_traj(er_sig, noise)
    ea = euler_anc_traj(raw_sig, noise)

    out = os.path.join(REPO, "tests", "anima_er_golden.h")
    with open(out, "w") as f:
        f.write("""/* anima_er_golden -- GENERATED by tests/gen/mkanimaer_golden.py: kSchedules from ComfyUI's own code,
 * kErSde / kEulerAnc from transcriptions of its inner loops. Do not edit. Regenerate with ComfyUI's
 * venv (see the script's docstring).
 *
 * kSchedules: ComfyUI's beta_scheduler called for real (exact; radiance's gen::schedule_flow_beta
 * must match bit for bit). kErSde / kEulerAnc: one trajectory each, N_STEPS steps of n channels
 * over len tokens, from transcriptions of ComfyUI's sample_er_sde /
 * sample_euler_ancestral_RF given radiance's own Philox noise -- radiance computes in f32, this in
 * f64, so the parity test allows a small tolerance.
 */
#pragma once
#include <cstdint>

namespace anima_er_golden {

constexpr int kN = %d;        /* channels */
constexpr int kLen = %d;      /* tokens per entry */
constexpr int kSteps = %d;    /* trajectory steps */
constexpr double kCfg = %.9g;
constexpr uint32_t kSeedLo = 0x%08Xu;
constexpr uint32_t kSeedHi = 0x%08Xu;

/* Initial state, cond and uncond velocities: [len][kN], row-major (token, channel). */
static const float kX0[] = {%s};
static const float kVc[] = {%s};
static const float kVn[] = {%s};

/* Beta schedules, one row per step count in kSchedSteps, kSchedLen rows long each. */
static const int kSchedSteps[] = {%s};
static const int kSchedLen[] = {%s};
static const float kSchedules[] = {
%s};

/* er_sde trajectory: the state after each of the kSteps steps, [kSteps][kLen*kN]. */
static const float kErSde[] = {
%s};

/* euler_ancestral trajectory: the state after each of the kSteps steps, [kSteps][kLen*kN]. */
static const float kEulerAnc[] = {
%s};

}  /* namespace anima_er_golden */
""" % (
            N_CH, N_TOK, N_STEPS, CFG, SEED_LO, SEED_HI,
            fmt(X0.ravel()), fmt(VC.ravel()), fmt(VN.ravel()),
            ", ".join(str(n) for n in SCHED_STEPS),
            ", ".join(str(len(schedules[n])) for n in SCHED_STEPS),
            ",\n".join("    " + fmt(schedules[n]) for n in SCHED_STEPS),
            ",\n".join("    " + fmt(step.ravel()) for step in er),
            ",\n".join("    " + fmt(step.ravel()) for step in ea),
        ))
    print("wrote", out)
    for n in SCHED_STEPS:
        print("  N=%2d schedule: %s" % (n, ["%.6f" % v for v in schedules[n]]))
    print("  er_sde final:", ["%.6f" % v for v in er[-1].ravel()])
    print("  euler_a final:", ["%.6f" % v for v in ea[-1].ravel()])


if __name__ == "__main__":
    main()