#!/usr/bin/env python3
"""gen_synthetic_case4.py -- build a synthetic case-4 capillary-wave run
directory with an EXACT known answer, then measure the analysis estimators'
instrument floors.  Pure standard library (no numpy): runs on the server
and on cluster head nodes.

Synthetic construction: at each plane time t the interface is EXACTLY
    eta(x, t) = y0 + a_s(t) * cos(k*x),   a_s(t) = a0 * Re[Talbot eta_hat](t)
i.e. the signed Prosperetti modal amplitude (single mode, no harmonics),
rendered as c = tanh((y - eta)/(sqrt(2)*Cn)) on the padded (NY, NXP) plane
grid, stored float32 exactly like the solver's pln dumps.  The analysis
estimator (a_proj) is then exact in the continuum limit, so any deviation
measured here is pure instrument floor: float32 storage + Chebyshev
quadrature + contour interpolation.

Outputs in --outdir:
  pln_*.bin            planes at --dt-pln cadence (float32, row-major)
  ycg.txt              t, ycg, vol (constants: slab equilibrium)
  diag_v_int.txt       9 columns, plausible spurious-current/diag values
  case4_reference_<ARM>.txt   oracle curve (via prosperetti.generate)
  truth_case4.txt      t, tau, a_signed  (the exact answer per plane)
  floor_case4.txt      per-estimator floor table (also printed)

Usage:
  python3 gen_synthetic_case4.py --arm A --a0 0.025 \
      --NY 257 --NX 64 --LX 3.0 --LY 5.0 --Cn 0.025 \
      --dt-pln 0.015 --t-tot 11.7 --outdir synth_run_A
"""
import argparse
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prosperetti as pros  # stdlib oracle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "B", "C"], required=True)
    ap.add_argument("--a0", type=float, required=True)
    ap.add_argument("--NY", type=int, required=True)
    ap.add_argument("--NX", type=int, required=True)
    ap.add_argument("--LX", type=float, required=True)
    ap.add_argument("--LY", type=float, required=True)
    ap.add_argument("--Cn", type=float, required=True)
    ap.add_argument("--dt-pln", type=float, default=0.015)
    ap.add_argument("--t-tot", type=float, default=11.7)
    ap.add_argument("--tau-max-ref", type=float, default=27.5)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    NY, NX, LX, LY, Cn = args.NY, args.NX, args.LX, args.LY, args.Cn
    NXP = 3 * NX // 2
    y0 = 0.5 * LY
    k = 2.0 * math.pi / LX
    w = math.sqrt(2.0) * Cn

    p = pros.ARMS[args.arm]
    w0 = pros.omega0(p)
    print("arm %s: omega0 = %.12g, a0 = %g, grid NY=%d NXP=%d, "
          "dt_pln=%g, t_tot=%g -> tau_end=%.3f"
          % (args.arm, w0, args.a0, NY, NXP, args.dt_pln, args.t_tot,
             w0 * args.t_tot))

    os.makedirs(args.outdir, exist_ok=True)

    # oracle reference curve (tau, |a|, |a|/a0)
    ref_path = os.path.join(args.outdir, "case4_reference_%s.txt" % args.arm)
    pros.generate(args.arm, args.a0, args.tau_max_ref, 0.01, ref_path)

    # grids
    y = [0.5 * LY * (1.0 - math.cos(math.pi * i / (NY - 1))) for i in range(NY)]
    x = [LX * (j / NXP - 0.5) for j in range(NXP)]
    ck = [math.cos(k * xj) for xj in x]
    v = [(yi - y0) / w for yi in y]

    # nonuniform trapezoid weights in y (estimator + analysis use the same)
    wy = [0.0] * NY
    wy[0] = 0.5 * (y[1] - y[0])
    wy[-1] = 0.5 * (y[-1] - y[-2])
    for i in range(1, NY - 1):
        wy[i] = 0.5 * (y[i + 1] - y[i - 1])
    dx = LX / NXP

    truth = []
    npl = int(math.floor(args.t_tot / args.dt_pln + 1e-9)) + 1
    for ipl in range(npl):
        t = ipl * args.dt_pln
        tau = w0 * t
        if t == 0.0:
            a_s = args.a0
        else:
            a_s = args.a0 * pros.talbot(
                lambda s: pros.eta_hat(s, p), t, 96, 22.0).real
        truth.append((t, tau, a_s))

        ts_ = [(a_s / w) * c for c in ck]
        flat = []
        for i in range(NY):
            vi = v[i]
            row = [math.tanh(vi - tj) for tj in ts_]
            flat.extend(row)
        buf = struct.pack("<%df" % (NY * NXP), *flat)
        with open(os.path.join(args.outdir, "pln_%.2f.bin" % t), "wb") as f:
            f.write(buf)
        if ipl % 100 == 0:
            print("  plane %d/%d  t=%.3f tau=%.3f a_s=%+.6e" %
                  (ipl, npl, t, tau, a_s))

    # ycg.txt / diag_v_int.txt (constants of the slab equilibrium)
    vol0 = LX * LY  # per unit z indicator volume of the half-filled channel
    with open(os.path.join(args.outdir, "ycg.txt"), "w") as f:
        t = 0.0
        while t <= args.t_tot + 1e-9:
            f.write("%.6f %.6f %.6f\n" % (t, y0, vol0 / 2.0))
            t += 2.0
    with open(os.path.join(args.outdir, "diag_v_int.txt"), "w") as f:
        t = 0.0
        while t <= args.t_tot + 1e-9:
            a_abs = abs(args.a0 * pros.talbot(
                lambda s: pros.eta_hat(s, p), t, 96, 22.0).real) if t > 0 else args.a0
            umax = w0 * a_abs
            f.write("%.6f %.6e %.6e %.6f %.6e %.6e %.6f %.6e %.6f\n"
                    % (t, umax, 0.3 * umax, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0))
            t += 0.5

    with open(os.path.join(args.outdir, "truth_case4.txt"), "w") as f:
        f.write("# t, tau, signed modal amplitude a_s (exact synthetic truth)\n")
        for t, tau, a_s in truth:
            f.write("%.6f %.8f %.10e\n" % (t, tau, a_s))

    # ---- estimator floor measurement (twin of analysis.py run_case4) ----
    ref = []
    with open(ref_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            cc = line.split()
            if len(cc) >= 2:
                ref.append((float(cc[0]), float(cc[1])))
    ref_tau = [r[0] for r in ref]
    ref_amp = [r[1] for r in ref]

    def interp_ref(tauq):
        lo, hi = 0, len(ref_tau) - 1
        if tauq <= ref_tau[0]:
            return ref_amp[0]
        if tauq >= ref_tau[-1]:
            return ref_amp[-1]
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if ref_tau[mid] <= tauq:
                lo = mid
            else:
                hi = mid
        fr = (tauq - ref_tau[lo]) / (ref_tau[hi] - ref_tau[lo])
        return ref_amp[lo] + fr * (ref_amp[hi] - ref_amp[lo])

    acc = [dict(sv=0.0, sv2=0.0, sc=0.0, sc2=0.0, sref=0.0, sref2=0.0,
                n=0, n0=0, maxv=0.0, maxc=0.0, maxr=0.0,
                err0v=None, err0c=None)]
    rows_out = []
    for (t, tau, a_s) in truth:
        with open(os.path.join(args.outdir, "pln_%.2f.bin" % t), "rb") as f:
            vals = struct.unpack("<%df" % (NY * NXP), f.read())
        # volume-projection estimator: a = -(1/LX) * dx * sum_j I_j cos(k x_j)
        I = [0.0] * NXP
        for i in range(NY):
            base = i * NXP
            wiy = wy[i]
            for j in range(NXP):
                I[j] += wiy * vals[base + j]
        a_vol = 0.0
        for j in range(NXP):
            a_vol += I[j] * ck[j]
        a_vol *= -dx / LX
        # contour estimator + crest metric
        yif = [0.0] * NXP
        for j in range(NXP):
            base = 0
            i = 0
            while i < NY - 1 and vals[i * NXP + j] <= 0.0:
                i += 1
            if i == 0:
                yif[j] = y[0]
            elif i >= NY - 1 and vals[i * NXP + j] <= 0.0:
                yif[j] = y[-1]
            else:
                c0v = vals[(i - 1) * NXP + j]
                c1v = vals[i * NXP + j]
                fr = -c0v / (c1v - c0v)
                yif[j] = y[i - 1] + fr * (y[i] - y[i - 1])
        a_cont = 0.0
        for j in range(NXP):
            a_cont += (yif[j] - y0) * ck[j]
        a_cont *= 2.0 * dx / LX
        crest = max(yif) - y0
        a_ref = interp_ref(tau)

        d = acc[0]
        if 0.0 <= tau <= 25.0:
            d["n"] += 1
            ev, ec = a_vol - a_s, a_cont - a_s
            d["sv"] += ev * ev
            d["sc"] += ec * ec
            rv = abs(a_vol) - a_ref
            rc = abs(a_cont) - a_ref
            d["sref"] += rv * rv
            d["sref2"] += rc * rc
            d["sref2x"] = d.get("sref2x", 0.0) + a_ref * a_ref
            if abs(ev) > d["maxv"]:
                d["maxv"] = abs(ev)
            if abs(ec) > d["maxc"]:
                d["maxc"] = abs(ec)
            if abs(rv) > d["maxr"]:
                d["maxr"] = abs(rv)
        if t == 0.0:
            d["err0v"] = a_vol - args.a0
            d["err0c"] = a_cont - args.a0
        rows_out.append((t, tau, a_vol, a_cont, crest, a_s, a_ref))

    d = acc[0]
    n = max(d["n"], 1)
    a0 = args.a0
    floor = {
        "n_planes_window": d["n"],
        "a_proj_vol_rms_signed_over_a0": math.sqrt(d["sv"] / n) / a0,
        "a_proj_vol_max_signed_over_a0": d["maxv"] / a0,
        "a_proj_vol_rms_vs_ref_over_a0": math.sqrt(d["sref"] / n) / a0,
        "a_proj_vol_rmsRel_vs_ref": math.sqrt(d["sref"] / max(d["sref2x"], 1e-300)),
        "a_proj_vol_max_vs_ref_over_a0": d["maxr"] / a0,
        "a_proj_cont_rms_signed_over_a0": math.sqrt(d["sc"] / n) / a0,
        "a_proj_cont_max_signed_over_a0": d["maxc"] / a0,
        "a_proj_vol_at_tau0_err": d["err0v"],
        "a_proj_cont_at_tau0_err": d["err0c"],
    }
    print("\nESTIMATOR FLOORS (window tau in [0, 25], %d planes):" % d["n"])
    for kk, vv in floor.items():
        print("  %-38s %s" % (kk, ("%.4e" % vv) if isinstance(vv, float) else vv))
    with open(os.path.join(args.outdir, "floor_case4.txt"), "w") as f:
        f.write("# case-4 synthetic estimator floors (gen_synthetic_case4.py)\n")
        for kk, vv in floor.items():
            f.write("%s %s\n" % (kk, ("%.6e" % vv) if isinstance(vv, float) else vv))
    with open(os.path.join(args.outdir, "estim_case4.txt"), "w") as f:
        f.write("# t, tau, a_vol, a_cont, crest, a_truth, |a|_ref\n")
        for r in rows_out:
            f.write("%.6f %.8f %.10e %.10e %.10e %.10e %.10e\n" % r)
    print("wrote %s: %d planes + reference + truth + floors"
          % (args.outdir, len(truth)))


if __name__ == "__main__":
    main()
