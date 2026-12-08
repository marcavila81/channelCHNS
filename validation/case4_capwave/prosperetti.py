#!/usr/bin/env python3
"""prosperetti.py -- exact two-fluid capillary-wave oracle for channelCHNS case 4.

Implements the Laplace-domain exact solution of the linearized two-fluid
gravity-capillary wave problem (two semi-infinite viscous fluids, flat
interface, single mode, release from rest) and inverts it with a fixed
Talbot contour quadrature.  Reference: G. Prosperetti, "Free oscillations
of drops and bubbles: the initial-value problem", Phys. Fluids 24, 1217
(1981).  Test data: S. Popinet's capwave test,
https://basilisk.fr/src/test/capwave.c (prosperetti.h table) and the Gerris
pages http://gerris.dalembert.upmc.fr/gerris/tests/tests/capwave.html
(subcases density, air-water, gravity).

Convention
----------
fluid 1 = TOP (y > 0), fluid 2 = BOTTOM (y < 0); gravity g >= 0 points
downward (-y); k = mode wavenumber; a0 = initial amplitude of
eta = a0*cos(k x); zero initial velocity.  The amplitude returned is the
crest height |a(t)| (the metric used by Basilisk/Gerris capwave and by the
case-4 gate).  Table time convention (all four reference tables):
tau = omega0 * t with omega0^2 = k*(sigma*k^2 + g*(rho2-rho1))/(rho1+rho2).

Laplace-domain system (unknowns Phi1, psi1, Phi2, psi2, eta_hat;
q_i^2 = k^2 + s*rho_i/mu_i, Re q_i > 0):
  R1  -k*Phi1 - (k^2/q1)*psi1 - s*eta = -a0      (kinematic, top)
  R2  +k*Phi2 + (k^2/q2)*psi2 - s*eta = -a0      (kinematic, bottom)
  R3   Phi1 + psi1 - Phi2 - psi2 = 0              (tangential velocity)
  R4  -2*mu1*k*Phi1 - mu1*(q1+k^2/q1)*psi1
       -2*mu2*k*Phi2 - mu2*(q2+k^2/q2)*psi2 = 0   (tangential stress)
  R5  (s*rho1+2*mu1*k^2)*Phi1 + 2*mu1*k^2*psi1
      -(s*rho2+2*mu2*k^2)*Phi2 - 2*mu2*k^2*psi2
      -(sigma*k^2 + g*(rho2-rho1))*eta = 0        (normal stress)
The inviscid limit reproduces omega0 exactly; the viscous branch-point
structure (s = -k^2*mu_i/rho_i) is handled by the Talbot contour.

Validation (2026-12-08, this project), vs Popinet's four tables:
  matched    rmsRel 1.1e-5   max|D|/a0 1.5e-5
  density10  rmsRel 8.3e-5   max|D|/a0 1.2e-4
  air-water  rmsRel 2.3e-5   max|D|/a0 3.9e-5
  gravity    rmsRel 8.7e-5   max|D|/a0 1.2e-4
Deviations sit at |a|-zero crossings and are the tables' own error; at
extrema the oracle matches the tables to their printed 5-6 digits, and the
oracle's M-convergence (96 -> 192 nodes, same r) is < 1e-8 relative.

Numerical warning (measured): the fixed-Talbot parameter r must enclose the
oscillatory pole pair (pi*r/(2*t) > Im s_pole) but the exp(r) cancellation
in double precision costs digits; for this problem r in [16, 22] is the
sweet spot and r >= 28 loses ~4 digits.  Do not raise r blindly.

Pure standard library (cmath); no third-party packages.

Usage
-----
  python3 prosperetti.py --selftest
  python3 prosperetti.py --check TABLE_FILE CASE     # CASE in
      {matched, density10, airwater, gravity}; run after fetching the
      reference tables (see reference_data/README.md)
  python3 prosperetti.py --arm A --a0 0.05 --tau-max 27.5 --dtau 0.01 \
      --out case4_reference_A.txt                     # generate gate curve
"""

import cmath
import math
import sys

# ----------------------------------------------------------------------
# parameters
# ----------------------------------------------------------------------

MU_BASILISK = 0.0182571749236  # dynamic viscosity of Popinet's matched case

# Popinet reference cases (k = 2*pi, a0 = 0.01, tau = omega0 t)
CASES = {
    "matched": dict(rho1=1.0, rho2=1.0,
                    mu1=MU_BASILISK, mu2=MU_BASILISK,
                    sigma=1.0, g=0.0, k=2.0 * math.pi),
    "density10": dict(rho1=1.0, rho2=0.1,
                     mu1=MU_BASILISK, mu2=MU_BASILISK,
                     sigma=1.0, g=0.0, k=2.0 * math.pi),
    "airwater": dict(rho1=0.0012, rho2=1.0,
                    mu1=MU_BASILISK * 1.8e-5 / 1.003e-3, mu2=MU_BASILISK,
                    sigma=1.0, g=0.0, k=2.0 * math.pi),
    "gravity": dict(rho1=0.1, rho2=1.0,
                    mu1=MU_BASILISK, mu2=MU_BASILISK,
                    sigma=0.0, g=50.0, k=2.0 * math.pi),
}

# channelCHNS case-4 arms (design frozen 2026-12-08; code units):
# Re = 31.62 (alpha = nu*k^2/omega0 = 0.064720, Popinet's matched alpha),
# sigma_code = 1/We = 1, k = 2*pi/lambda with lambda = 3,
# light phase (c=+1, rho_r) on top, Bo = 0.20 -> g = Bo*sigma/(rho2-rho1) = 1.
RE_CASE4 = 31.62
K_CASE4 = 2.0 * math.pi / 3.0

ARMS = {
    "A": dict(rho1=1.0, rho2=1.0,
              mu1=1.0 / RE_CASE4, mu2=1.0 / RE_CASE4,
              sigma=1.0, g=0.0, k=K_CASE4),
    "B": dict(rho1=0.8, rho2=1.0,
              mu1=1.0 / RE_CASE4, mu2=1.0 / RE_CASE4,
              sigma=1.0, g=1.0, k=K_CASE4),
    "C": dict(rho1=0.8, rho2=1.0,
              mu1=0.5 / RE_CASE4, mu2=1.0 / RE_CASE4,
              sigma=1.0, g=1.0, k=K_CASE4),
}

# ----------------------------------------------------------------------
# Laplace-domain solution
# ----------------------------------------------------------------------

def solve5(M, b):
    """5x5 complex Gaussian elimination with partial pivoting."""
    A = [row[:] for row in M]
    x = b[:]
    n = 5
    for i in range(n):
        piv, best = i, abs(A[i][i])
        for r in range(i + 1, n):
            v = abs(A[r][i])
            if v > best:
                best, piv = v, r
        if best == 0.0:
            raise ValueError("singular matrix")
        if piv != i:
            A[i], A[piv] = A[piv], A[i]
            x[i], x[piv] = x[piv], x[i]
        aii = A[i][i]
        for r in range(i + 1, n):
            f = A[r][i] / aii
            if f == 0:
                continue
            for c in range(i, n):
                A[r][c] -= f * A[i][c]
            x[r] -= f * x[i]
    xx = [0j] * n
    for i in range(n - 1, -1, -1):
        s = x[i]
        for c in range(i + 1, n):
            s -= A[i][c] * xx[c]
        xx[i] = s / A[i][i]
    return xx


def eta_hat(s, p):
    """eta_hat(s)/a0 for the two-fluid problem, params dict p."""
    k = p["k"]
    k2 = k * k
    q1 = cmath.sqrt(k2 + s * (p["rho1"] / p["mu1"]))
    q2 = cmath.sqrt(k2 + s * (p["rho2"] / p["mu2"]))
    k2q1 = k2 / q1
    k2q2 = k2 / q2
    mu1, mu2 = p["mu1"], p["mu2"]
    M = [
        [-k, -k2q1, 0, 0, -s],
        [0, 0, k, k2q2, -s],
        [1, 1, -1, -1, 0],
        [-2 * mu1 * k, -mu1 * (q1 + k2q1),
         -2 * mu2 * k, -mu2 * (q2 + k2q2), 0],
        [s * p["rho1"] + 2 * mu1 * k2, 2 * mu1 * k2,
         -(s * p["rho2"] + 2 * mu2 * k2), -2 * mu2 * k2,
         -(p["sigma"] * k2 + p["g"] * (p["rho2"] - p["rho1"]))],
    ]
    b = [-1, -1, 0, 0, 0]
    return solve5(M, b)[4]


def talbot(F, t, M=96, r=22.0):
    """Fixed-Talbot inversion of F at time t.

    s(theta) = (r/t)*(theta*cot(theta) + i*theta), midpoint trapezoid,
    M nodes; encloses all singularities with |Im s| < pi*r/(2t).
    """
    rt = r / t
    sr = 0.0
    si = 0.0
    for j in range(M):
        th = -math.pi + 2.0 * math.pi * (j + 0.5) / M
        c = 1.0 / math.tan(th)
        sc = 1.0 / (math.sin(th) ** 2)
        Fs = F(complex(rt * th * c, rt * th))
        ee = math.exp(r * th * c)
        ph = r * th
        er = ee * math.cos(ph)
        ei = ee * math.sin(ph)
        ar = Fs.real * er - Fs.imag * ei
        ai = Fs.real * ei + Fs.imag * er
        dre = rt * (c - th * sc)
        sr += ar * dre - ai * rt
        si += ar * rt + ai * dre
    # f = (1/(2 pi i)) * (2 pi / M) * sum = -i * sum / M
    return complex(si / M, -sr / M)


def omega0(p):
    return math.sqrt(
        (p["sigma"] * p["k"] ** 3 + p["g"] * p["k"] * (p["rho2"] - p["rho1"]))
        / (p["rho1"] + p["rho2"]))


def amplitude(p, tau, a0, M=96, r=22.0):
    """Crest height |a(tau)| at table time tau = omega0 * t."""
    if tau == 0.0:
        return a0
    t = tau / omega0(p)
    return a0 * abs(talbot(lambda s: eta_hat(s, p), t, M, r).real)


# ----------------------------------------------------------------------
# self-test vectors (generated by the validated JS reference
# implementation, 2026-12-08, M=192, r=22).  Port tolerance: uniform 1e-5
# relative.  The vectors carry the cross-platform libm rounding spread of
# the fixed-Talbot sum (measured vs the JS reference: Linux x86 ~1e-7,
# Apple Silicon up to 2.6e-6, occurring at tau=5 as well as tau=27, so
# the spread is not confined to late tau), not port error.  Genuine
# implementation bugs deviate by >1e-2, so the test stays razor-sharp.
# ----------------------------------------------------------------------

VEC_OMEGA0 = {"A": 2.14325044527, "B": 2.31011350885, "C": 2.31011350885}

VECTORS = {
    "A": [
        (0.5, 0.89064585726), (1.0, 0.60738655850), (1.5, 0.22790320466),
        (2.0, 0.16194134821), (2.5, 0.48380542081), (3.0, 0.68093295574),
        (3.5, 0.72687870565), (5.0, 0.14653319736), (7.5, 0.41918429878),
        (10.0, 0.33459782716), (15.0, 0.11368179419),
        (20.0, 0.093219998907), (27.0, 0.047542301025)],
    "B": [
        (0.5, 0.89079800161), (1.0, 0.60819347113), (1.5, 0.22985345374),
        (2.0, 0.15865748815), (2.5, 0.47944721194), (3.0, 0.67620314721),
        (3.5, 0.72276868577), (5.0, 0.14919399459), (7.5, 0.41584814265),
        (10.0, 0.32744459430), (15.0, 0.11369500034),
        (20.0, 0.088357026948), (27.0, 0.044410814928)],
    "C": [
        (0.5, 0.88867941946), (1.0, 0.59771525271), (1.5, 0.20585281631),
        (2.0, 0.19707383374), (2.5, 0.52764050746), (3.0, 0.72471390730),
        (3.5, 0.75969193460), (5.0, 0.10398540005), (7.5, 0.43437315478),
        (10.0, 0.40480199409), (15.0, 0.087858052761),
        (20.0, 0.15097910871), (27.0, 0.085038118734)],
}

# matched Popinet case, tau = 3.0 (M=192, r=20)
VEC_MATCHED = (3.0, 0.68095046945)


def selftest():
    ok = True
    # Talbot on known pairs
    f = talbot(lambda s: 1.0 / (s + 1.0), 0.7, 96, 10.0).real
    err = abs(f - math.exp(-0.7))
    print("talbot 1/(s+1) @ t=0.7:  err = %.2e" % err)
    ok &= err < 1e-9
    Om = 11.1366559937
    f = talbot(lambda s: s / (s * s + Om * Om), 1.0, 96, 12.0).real
    err = abs(f - math.cos(Om))
    print("talbot s/(s^2+Om^2) @ t=1: err = %.2e" % err)
    ok &= err < 1e-8
    # omega0 values
    for name, p in list(ARMS.items()):
        w = omega0(p)
        err = abs(w - VEC_OMEGA0[name]) / VEC_OMEGA0[name]
        print("arm %s omega0 = %.12g  (ref %.12g, err %.1e)"
              % (name, w, VEC_OMEGA0[name], err))
        ok &= err < 1e-9
    # arm vectors
    for name, vecs in VECTORS.items():
        p = ARMS[name]
        mx = 0.0
        mx_tau = 0.0
        okarm = True
        for tau, v in vecs:
            a = abs(talbot(lambda s: eta_hat(s, p), tau / omega0(p), 192, 22.0).real)
            rel = abs(a - v) / max(abs(v), 1e-12)
            if rel > mx:
                mx, mx_tau = rel, tau
            okarm &= rel <= 1e-5
        print("arm %s: max rel dev = %.2e at tau=%.1f (tol 1e-5)"
              % (name, mx, mx_tau))
        ok &= okarm
    # matched Popinet case
    p = CASES["matched"]
    a = abs(talbot(lambda s: eta_hat(s, p), VEC_MATCHED[0] / omega0(p), 192, 20.0).real)
    err = abs(a - VEC_MATCHED[1]) / VEC_MATCHED[1]
    print("matched tau=3: rel dev = %.2e" % err)
    ok &= err < 1e-5
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


# ----------------------------------------------------------------------
# table check (ladder rung) and curve generation
# ----------------------------------------------------------------------

def check_table(path, case):
    p = CASES[case]
    w = omega0(p)
    rows = []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    rows.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    pass
    n = 0
    sum_d2 = 0.0
    sum_r2 = 0.0
    max_d = 0.0
    worst = None
    for tau, ref in rows:
        if tau <= 0:
            continue
        calc = amplitude(p, tau, 0.01)
        d = calc - ref
        n += 1
        sum_d2 += d * d
        sum_r2 += ref * ref
        if abs(d) > max_d:
            max_d = abs(d)
            worst = (tau, ref, calc)
    if n == 0:
        print("ERROR: no data rows parsed from %s "
              "(file empty, HTML error page, or wrong format)" % path)
        sys.exit(1)
    rms = math.sqrt(sum_d2 / sum_r2)
    print("case %-10s rows=%d  rmsRel=%.3e  max|D|/a0=%.3e  worst tau=%.4f "
          "ref=%.6e calc=%.6e" % (case, n, rms, max_d / 0.01,
                                  worst[0], worst[1], worst[2]))
    print("PASS guidance: rmsRel < 3e-4 (tables' own precision is the floor)")
    return rms


def generate(arm, a0, tau_max, dtau, out, M=96, r=22.0):
    p = ARMS[arm]
    w = omega0(p)
    with open(out, "w") as fh:
        fh.write("# case-4 capillary-wave reference, arm %s\n" % arm)
        fh.write("# params: %s\n" % sorted(p.items()))
        fh.write("# omega0 = %.12g, a0 = %g, release from rest\n" % (w, a0))
        fh.write("# columns: tau = omega0*t, crest height |a| (code units), |a|/a0\n")
        fh.write("# generated by prosperetti.py (Talbot M=%d, r=%g)\n" % (M, r))
        tau = 0.0
        while tau <= tau_max + 1e-12:
            a = amplitude(p, tau, a0, M, r)
            fh.write("%.8f %.10e %.12f\n" % (tau, a, a / a0))
            tau += dtau
    print("wrote %s (arm %s, tau <= %g)" % (out, arm, tau_max))


def main():
    args = sys.argv[1:]
    if not args or args[0] == "--selftest":
        sys.exit(0 if selftest() else 1)
    if args[0] == "--check":
        sys.exit(0 if check_table(args[1], args[2]) < 3e-4 else 1)
    if args[0] == "--arm":
        arm = args[1]
        a0 = 0.05
        tau_max = 27.5
        dtau = 0.01
        out = "case4_reference_%s.txt" % arm
        rest = args[2:]
        for i in range(0, len(rest) - 1, 2):
            key = rest[i].lstrip("-")
            val = rest[i + 1]
            if key == "a0":
                a0 = float(val)
            elif key == "tau-max":
                tau_max = float(val)
            elif key == "dtau":
                dtau = float(val)
            elif key == "out":
                out = val
        generate(arm, a0, tau_max, dtau, out)
        return
    print(__doc__)


if __name__ == "__main__":
    main()
