#!/usr/bin/env python3
"""Validation-case analyzer for channelCHNS.

Reads the output directory of a run (pln_*.bin, ycg.txt, diag_v_int.txt,
run_info.txt), computes the validation metrics, checks them against the
oracle in the case JSON, optionally compares against reference metrics, and
writes metrics.json + PNG plots into the data directory.

Usage:
    python analysis.py --case case1_static_cap/case1_static_cap_th50_Bo0.json --data output/
    python analysis.py --case case1_static_cap/sanity_th50_Bo0_coarse.json --data output_sanity/
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
# numpy 2.x removed np.trapz (renamed np.trapezoid); restore the alias so the
# harness runs on both numpy generations (bit at the cluster's python 3.14
# numpy 2.x, and the older local numpy). Remove when numpy>=2 is pinned.
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def landmarks(c, x, y):
    """Sub-cell c=0 landmarks of a bottom-wall drop on a pln plane: (h, r0, rmax, y_rmax)."""
    def cross(vals, coords):
        s = np.sign(vals)
        idx = np.where(np.diff(s) != 0)[0]
        return [coords[i] + vals[i] / (vals[i] - vals[i + 1]) * (coords[i + 1] - coords[i])
                for i in idx]
    ax = int(np.argmin(np.abs(x)))
    hc = cross(c[:, ax], y)
    h = max(hc) if hc else float("nan")
    wc = [abs(cc) for cc in cross(c[0, :], x)]
    r0 = float(np.mean(wc)) if wc else float("nan")
    rmax, y_rmax = 0.0, float("nan")
    for i in range(c.shape[0]):
        pos = [cc for cc in cross(c[i, :], x) if cc > 0]
        if pos and max(pos) > rmax:
            rmax, y_rmax = max(pos), y[i]
    return h, r0, rmax, y_rmax


def run_case2(case, case_path, args):
    """YL-equilibrium case (case_type=yl_equilibrium): stationarity metrics vs the
    analytic member, plus a first-use mu-flatness report (no tolerance yet)."""
    DATA = Path(args.data)
    ri = case["runtime_input"]
    ct = case["compile_time"]
    NY = int(ct["grid"]["NY"]); NX = int(ct["grid"]["NX"]); NZ = int(ct["grid"]["NZ"])
    NXP = 3 * NX // 2
    LX, LY, LZ = (float(ct["domain"][k]) for k in ("LX", "LY", "LZ"))
    Cn = float(ct["Cn"])

    hard = case.get("hard_checks", {})
    need = [f for f in hard.get("files", []) if not f.endswith(".bin")]
    if "ycg.txt" not in need: need.append("ycg.txt")
    if "diag_v_int.txt" not in need: need.append("diag_v_int.txt")
    missing = [f for f in need if not (DATA / f).exists()]
    if not list(DATA.glob("pln_*.bin")): missing.append("pln_*.bin")
    if missing:
        print("HARD CHECK FAIL: missing files:", missing); sys.exit(2)

# NOTE: p_y=0 Chebyshev hardcoded here (case ran p_y=0); only run_case4 honors design.p_y

    y = LY * 0.5 * (1.0 - np.cos(np.pi * np.arange(NY) / (NY - 1)))
    x = LX * (np.arange(NXP) / NXP - 0.5)

    pln_files = sorted(DATA.glob("pln_*.bin"), key=lambda p: float(p.stem.split("_")[1]))
    pln0, pln_last = pln_files[0], pln_files[-1]
    t0 = float(pln0.stem.split("_")[1]); t_end = float(pln_last.stem.split("_")[1])
    c0 = np.fromfile(pln0, dtype=np.float32).reshape(NY, NXP)
    c = np.fromfile(pln_last, dtype=np.float32).reshape(NY, NXP)
    h0, r00, rmax0, _ = landmarks(c0, x, y)
    h1, r01, rmax1, y_rmax1 = landmarks(c, x, y)
    print(f"landmarks t={t0}: h={h0:.4f} r0={r00:.4f} rmax={rmax0:.4f}")
    print(f"landmarks t={t_end}: h={h1:.4f} r0={r01:.4f} rmax={rmax1:.4f} @y={y_rmax1:.4f}")
    landmark_drift_max = float(max(abs(h1 - h0), abs(r01 - r00), abs(rmax1 - rmax0)))
    print(f"landmark drift max = {landmark_drift_max:.3e}")

    # analytic member profile shipped with the IC
    ic = case.get("ic_files", {})
    prof = case_path.parent / ic.get("case2_yl_profile.txt", "ic/case2_yl_profile.txt")
    pr, ph = np.loadtxt(prof, unpack=True) if prof.exists() else (None, None)
    if pr is not None:
        print(f"member: h={ph.max():.4f} r0={pr[0]:.4f} rmax={pr.max():.4f}")
        # shape deviation at t_end: measured interface vs member profile
        y_if = np.full(NXP, np.nan)
        for j in range(NXP):
            col = c[:, j]; above = col > 0.0
            cr = np.where(above[:-1] != above[1:])[0]
            if len(cr) == 0: continue
            k = cr[-1]
            y_if[j] = y[k] + (0.0 - col[k]) * (y[k + 1] - y[k]) / (col[k + 1] - col[k])
        m = ~np.isnan(y_if) & (np.abs(x) <= pr[0])
        _o = np.argsort(pr)
        h_mem = np.interp(np.abs(x[m]), pr[_o], ph[_o])
        print(f"shape vs member at t={t_end}: rms {np.sqrt(np.mean((y_if[m]-h_mem)**2)):.4e}, "
              f"mean {np.mean(y_if[m]-h_mem):+.4e} over |x|<=r0")

    ts, ycg, vol = np.loadtxt(DATA / "ycg.txt", unpack=True)
    volume_rel_drift_abs = abs(float((vol[-1] - vol[0]) / vol[0]))
    cg_abs_drift = abs(float(ycg[-1] - ycg[0]))
    print(f"V rel drift {volume_rel_drift_abs:.3e}; cg drift {cg_abs_drift:.3e}")

    _D = np.loadtxt(DATA / "diag_v_int.txt")
    dt_, umax_cap, urms_cap, Ifrac = _D[:, 0], _D[:, 1], _D[:, 2], _D[:, 3]
    Mw, Mws = _D[:, 6], _D[:, 8]
    settled = dt_ > 0.75 * dt_[-1]
    slope10 = float(abs(np.polyfit(dt_[settled], Ifrac[settled], 1)[0]) * 10.0)
    print(f"diag rows {len(dt_)}; M_int_w {Mw[0]:.6f} -> {Mw[-1]:.6f} "
          f"({(Mw[-1]-Mw[0])/Mw[0]:+.3%}); M_int_w_s {Mws[0]:.6f} -> {Mws[-1]:.6f}")
    print(f"max umax_cap {umax_cap.max():.3e}; max u_int_rms_cap {urms_cap.max():.3e}; "
          f"Ifrac settled slope {slope10:.3e}/10t")

    # mu-flatness on the last plane (first use: report only, no tolerance)
    dx = LX / NXP
    d2x = np.gradient(np.gradient(c, dx, axis=1, edge_order=2), dx, axis=1, edge_order=2)
    d2y = np.gradient(np.gradient(c, y, axis=0, edge_order=2), y, axis=0, edge_order=2)
    mu = -Cn**2 * (d2x + d2y) + c**3 - c
    for nm, m in (("bulk liquid c>0.9", c > 0.9), ("bulk gas c<-0.9", c < -0.9),
                  ("interface |c|<=0.9", np.abs(c) <= 0.9)):
        if m.any():
            print(f"mu[{nm}]: mean {mu[m].mean():+.4e} std {mu[m].std():.4e} n={int(m.sum())}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    pc = ax[0].pcolormesh(x, y, c, shading="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(pc, ax=ax[0]); ax[0].set_title(f"c at t={t_end}")
    if pr is not None: ax[0].plot(pr, ph, "k-", lw=2, label="YL member"); ax[0].legend()
    ax[1].plot(ts, vol / vol[0], "o-"); ax[1].set_title("V(t)/V(0)"); ax[1].set_xlabel("t")
    fig.tight_layout(); fig.savefig(DATA / "case2_phasefield.png", dpi=150); plt.close(fig)

    metrics = {
        "landmark_drift_max": landmark_drift_max,
        "volume_rel_drift_abs": volume_rel_drift_abs,
        "cg_abs_drift": cg_abs_drift,
        "umax_cap": float(umax_cap.max()),
        "u_int_rms_cap": float(urms_cap.max()),
        "Ifrac_settled_slope_per10t": slope10,
        "M_int_w_rel_drift_abs": abs(float(Mw[-1] / Mw[0] - 1.0)),
    }
    if hard.get("all_finite", False):
        vals = np.concatenate([c.ravel(), c0.ravel(), ycg, vol, dt_, umax_cap, urms_cap, Ifrac, Mw])
        if not np.all(np.isfinite(vals)):
            print("HARD CHECK FAIL: non-finite values in outputs"); sys.exit(2)

    print(f"validation case: {case['name']}")
    allpass = True
    for k, spec in case["oracle"].items():
        v = metrics[k]
        if "expected" in spec:
            ok = abs(v - spec["expected"]) <= spec["abs_tol"]
        else:
            ok = v <= spec["max"]
        allpass &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}: {v:.3e} vs max {spec.get('max')}")
    rep = case.get("reported_not_gated", {})
    if rep:
        print("reported (not gated): " + (rep.get("note", "") or ""))
        for k in rep:
            if k in metrics and k != "note":
                print(f"  {k}: {metrics[k]:.3e}")
    metrics_out = {"case": case["name"], "t_end": t_end, "metrics": metrics,
                   "oracle_pass": bool(allpass)}
    with open(DATA / "metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    print("ORACLE:", "PASS" if allpass else "FAIL")
    sys.exit(0 if allpass else 1)


def run_case3(case, case_path, args):
    """Detachment case (case_type=detachment_rise): agreement with the
    Young--Laplace fold, tested from both sides of the threshold.

    Attached rung: seeded marginally above the fold volume V*, the drop
    drains below V* and stays attached (the wall row never empties).
    Detached rung: seeded well above V*, the drop departs through
    lift-off (wall row empties) at t_pinch with V_pinch > V*.
    The honest volume ledger M_int_w is gated in both rungs. The rise
    phase is reported, not gated: at this confinement (R_eq/R_c ~ 0.5)
    the terminal velocity is set by the channel geometry and has no
    analytic oracle (validation.tex, case 3)."""
    DATA = Path(args.data)
    ct = case["compile_time"]
    NY = int(ct["grid"]["NY"]); NX = int(ct["grid"]["NX"])
    NXP = 3 * NX // 2
    LX, LY, LZ = (float(ct["domain"][k]) for k in ("LX", "LY", "LZ"))
    V_fold = float(case["design"]["V_fold"])

    hard = case.get("hard_checks", {})
    need = [f for f in hard.get("files", []) if not f.endswith(".bin")]
    if "ycg.txt" not in need: need.append("ycg.txt")
    if "diag_v_int.txt" not in need: need.append("diag_v_int.txt")
    missing = [f for f in need if not (DATA / f).exists()]
    if not list(DATA.glob("pln_*.bin")): missing.append("pln_*.bin")
    if missing:
        print("HARD CHECK FAIL: missing files:", missing); sys.exit(2)

# NOTE: p_y=0 Chebyshev hardcoded here (case ran p_y=0); only run_case4 honors design.p_y

    y = LY * 0.5 * (1.0 - np.cos(np.pi * np.arange(NY) / (NY - 1)))
    x = LX * (np.arange(NXP) / NXP - 0.5)

    # per-plane wall-row state: positive-cell count and contact radius r0
    pln_files = sorted(DATA.glob("pln_*.bin"), key=lambda p: float(p.stem.split("_")[1]))
    ts = np.array([float(p.stem.split("_")[1]) for p in pln_files])
    t_end = float(ts[-1])
    npos_wall = np.empty(len(pln_files), dtype=int)
    r0 = np.empty(len(pln_files))
    finite_all = True
    c_last = None
    for k, p in enumerate(pln_files):
        c = np.fromfile(p, dtype=np.float32).reshape(NY, NXP)
        finite_all &= bool(np.all(np.isfinite(c)))
        npos_wall[k] = int(np.sum(c[0, :] > 0.0))
        _, r0k, _, _ = landmarks(c, x, y)
        r0[k] = r0k
        c_last = c
    print(f"{len(pln_files)} planes, t_end={t_end:.2f}; "
          f"r0 t0={r0[0]:.4f} end={r0[-1]:.4f} (nan = wall row empty)")

    tsY, ycg, vol = np.loadtxt(DATA / "ycg.txt", unpack=True)
    _D = np.loadtxt(DATA / "diag_v_int.txt")
    td_, umax, Mw = _D[:, 0], _D[:, 1], _D[:, 6]
    finite_all &= bool(np.all(np.isfinite(np.concatenate([tsY, ycg, vol, td_, umax, Mw]))))
    if hard.get("all_finite", False) and not finite_all:
        print("HARD CHECK FAIL: non-finite values in outputs"); sys.exit(2)

    # fold crossing of the indicator volume (ycg.txt column 3)
    below = np.where(vol < V_fold)[0]
    t_cross = float(tsY[below[0]]) if len(below) else float("nan")

    # pinch: first plane whose wall row has no positive cells
    pinch_idx = np.where(npos_wall == 0)[0]
    if len(pinch_idx):
        t_pinch = float(ts[pinch_idx[0]])
        V_pinch = float(np.interp(t_pinch, tsY, vol))
        attached = False
    else:
        t_pinch, V_pinch = float("nan"), float("nan")
        attached = True

    # honest ledger: whole-run LS slope of M_int_w, in % per 10 t
    ledg = float(abs(np.polyfit(td_, Mw, 1)[0]) * 10.0 / Mw[0] * 100.0)
    # rise-phase report: last-10t ycg slope (terminal only if past settling)
    mU = (tsY >= t_end - 10.0) & (tsY <= t_end)
    U_inf_post = float(np.polyfit(tsY[mU], ycg[mU], 1)[0]) if int(mU.sum()) > 2 else float("nan")
    if np.any(np.isfinite(r0)):
        r0_min_ratio = float(np.nanmin(r0) / r0[0])
    else:
        r0_min_ratio = float("nan")

    metrics = {
        "attached_through_end": bool(attached),
        "pinched_by_end": bool(not attached),
        "t_cross_below_fold": t_cross,
        "t_pinch": t_pinch,
        "V_pinch": V_pinch,
        "r0_min_ratio": r0_min_ratio,
        "M_int_w_rel_drift_pct_per_10t": ledg,
        "U_inf_post_last10t": U_inf_post,
        "umax_max": float(umax.max()),
        "V_rel_end": float(vol[-1] / vol[0] - 1.0),
    }
    print(f"t_cross_below_fold={t_cross:.4f}  t_pinch={t_pinch}  V_pinch={V_pinch}")
    print(f"ledger {ledg:.4f}%/10t  r0_min_ratio {r0_min_ratio:.4f}  "
          f"U_last10t {U_inf_post:.5f}  umax_max {umax.max():.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    pc = ax[0].pcolormesh(x, y, c_last, shading="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(pc, ax=ax[0]); ax[0].set_title(f"c at t={t_end}")
    ax[1].plot(tsY, vol / vol[0], "-", label="V/V0 (indicator)")
    ax[1].plot(td_, Mw / Mw[0], "-", label="M_int_w/M(0)")
    ax[1].axhline(1.0, color="k", ls=":", lw=0.6)
    if np.isfinite(t_pinch): ax[1].axvline(t_pinch, color="C3", ls=":", lw=1.0)
    ax[1].set_xlabel("t"); ax[1].legend(); ax[1].set_title("volume ledger")
    fig.tight_layout(); fig.savefig(DATA / "case3_timeseries.png", dpi=150); plt.close(fig)

    print(f"validation case: {case['name']}")
    allpass = True
    for k, spec in case["oracle"].items():
        v = metrics[k]
        if "is_true" in spec:
            ok = bool(v) == bool(spec["is_true"])
        elif "band" in spec:
            ok = bool(np.isfinite(v)) and spec["band"][0] <= v <= spec["band"][1]
        elif "min" in spec:
            ok = bool(np.isfinite(v)) and v >= spec["min"]
        elif "max" in spec:
            ok = bool(np.isfinite(v)) and v <= spec["max"]
        else:
            ok = abs(v - spec["expected"]) <= spec["abs_tol"]
        allpass &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}: {v} vs {spec}")
    rep = case.get("reported_not_gated", {})
    if rep:
        print("reported (not gated): " + (rep.get("note", "") or ""))
        for k in rep:
            if k in metrics and k != "note":
                print(f"  {k}: {metrics[k]}")
    metrics_out = {"case": case["name"], "t_end": t_end, "metrics": metrics,
                   "oracle_pass": bool(allpass)}
    with open(DATA / "metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    print("ORACLE:", "PASS" if allpass else "FAIL")
    sys.exit(0 if allpass else 1)


def run_case4(case, case_path, args):
    """Capillary-wave decay case (case_type=capwave): modal-amplitude decay of
    a single-mode slab interface vs the exact two-fluid Prosperetti oracle
    (reference curve file, generated by case4_capwave/prosperetti.py --arm ...).

    Primary estimator a_vol (volume projection): for a saturated, y-translated
    interface profile the column integral obeys the exact identity
    I_j = int c dy = LY - 2*eta(x_j), so the cosine projection of -I/2
    recovers the modal amplitude with no contour interpolation:
        a_vol = -(1/LX) * dx * sum_j I_j cos(k x_j),   k = 2*pi/LX.
    Synthetic floor (gen_synthetic_case4.py, this grid): rms 6.8e-5*a0,
    max 1.1e-4*a0, dominated by float32 plane storage.  Reported alongside,
    NOT primary: contour projection a_cont and the crest metric
    max(y_if) - y0 (Basilisk capwave's own max metric); both carry an
    O(dy^2) linear-interpolation bias, measured 2-3e-2*a0 on the same
    synthetic run.  Gate metric: |a_meas| vs |a_ref(tau)| on
    tau in [tau_min, tau_max] (design block), tau = omega0*t.
    """
    DATA = Path(args.data)
    ct = case["compile_time"]
    NY = int(ct["grid"]["NY"]); NX = int(ct["grid"]["NX"])
    NXP = 3 * NX // 2
    LX, LY = (float(ct["domain"][k]) for k in ("LX", "LY"))
    y0 = 0.5 * LY
    dsg = case["design"]
    a0 = float(dsg["a0"])
    k = 2.0 * np.pi / LX
    tau_min = float(dsg.get("tau_min", 0.0))
    tau_max = float(dsg.get("tau_max", 25.0))
    # Plane dump times: pln_%.2f.bin filenames are CENT-ROUNDED, so for a
    # cadence like dt_pln = 0.015 the filename time is up to 0.005 off the
    # true dump time (tau error up to 0.011, which near |a| zero crossings
    # corrupts the gate metric at the 1e-2*a0 level).  Reconstruct exact
    # times from the uniform cadence and hard-check the filenames agree
    # within the half-cent rounding bound.
    dt_pln = float(dsg.get("dt_pln", case.get("runtime_input", {}).get("dt_pln", 0.0)))
    if dt_pln <= 0.0:
        print("HARD CHECK FAIL: case 4 needs design.dt_pln (or runtime_input.dt_pln): "
              "pln_%.2f filenames are cent-rounded and tau needs exact dump times")
        sys.exit(2)

    hard = case.get("hard_checks", {})
    need = [f for f in hard.get("files", []) if not f.endswith(".bin")]
    if "ycg.txt" not in need: need.append("ycg.txt")
    if "diag_v_int.txt" not in need: need.append("diag_v_int.txt")
    missing = [f for f in need if not (DATA / f).exists()]
    if not list(DATA.glob("pln_*.bin")): missing.append("pln_*.bin")
    if missing:
        print("HARD CHECK FAIL: missing files:", missing); sys.exit(2)

    # wall-normal nodes: p_y blend, mirrors mod_compFD.cu exactly (p_y=0 -> Chebyshev)
    p_y = float(dsg.get("p_y", 0.0))
    iy = np.arange(NY)
    y = LY * 0.5 * (2.0 * (1.0 - p_y) * (0.5 - 0.5 * np.cos(np.pi * iy / (NY - 1)))
                    + 2.0 * p_y * iy / (NY - 1))
    x = LX * (np.arange(NXP) / NXP - 0.5)
    ck = np.cos(k * x)
    dx = LX / NXP
    # nonuniform trapezoid weights in y (sum = LY exactly)
    wy = np.empty(NY)
    wy[0] = 0.5 * (y[1] - y[0]); wy[-1] = 0.5 * (y[-1] - y[-2])
    wy[1:-1] = 0.5 * (y[2:] - y[:-2])

    # ---------- oracle reference curve ----------
    ref_path = case_path.parent / dsg["reference_curve"]
    w0 = None
    ref_tau, ref_amp = [], []
    with open(ref_path) as f:
        for line in f:
            if line.startswith("#"):
                if "omega0 = " in line:
                    w0 = float(line.split("omega0 = ")[1].split()[0].rstrip(","))
                continue
            cc = line.split()
            if len(cc) >= 2:
                ref_tau.append(float(cc[0])); ref_amp.append(float(cc[1]))
    if w0 is None or not ref_tau:
        print(f"HARD CHECK FAIL: reference curve {ref_path} lacks omega0 header or data")
        sys.exit(2)
    ref_tau = np.array(ref_tau); ref_amp = np.array(ref_amp)
    if "omega0_expected" in dsg:
        w0_exp = float(dsg["omega0_expected"])
        if abs(w0 - w0_exp) > 1e-6 * w0_exp:
            print(f"HARD CHECK FAIL: reference omega0 {w0:.12g} != design "
                  f"omega0_expected {w0_exp:.12g}")
            sys.exit(2)
    print(f"reference curve: {ref_path.name} ({len(ref_tau)} rows, tau<= {ref_tau[-1]:.2f}), "
          f"omega0 = {w0:.12g}")

    # ---------- per-plane estimators ----------
    pln_files = sorted(DATA.glob("pln_*.bin"), key=lambda p: float(p.stem.split("_")[1]))
    finite_all = True
    ts, taus, a_vols, a_conts, crests, a_refs = [], [], [], [], [], []
    jj = np.arange(NXP)
    t_off = float(pln_files[0].stem.split("_")[1])
    for i_p, p in enumerate(pln_files):
        t = t_off + i_p * dt_pln
        t_name = float(p.stem.split("_")[1])
        if abs(t - t_name) > 0.0051:
            print(f"HARD CHECK FAIL: {p.name}: filename t={t_name:.2f} inconsistent "
                  f"with uniform cadence dt_pln={dt_pln} (expected {t:.4f}); "
                  f"plane set is not a uniform dt_pln sequence")
            sys.exit(2)
        c = np.fromfile(p, dtype=np.float32).reshape(NY, NXP)
        finite_all &= bool(np.all(np.isfinite(c)))
        # volume projection (primary)
        I = wy @ c
        a_vol = float(-(dx / LX) * (I @ ck))
        # contour: first c=0 crossing from the bottom (light phase above)
        above = c > 0.0
        any_above = above.any(axis=0)
        idx = np.argmax(above, axis=0)
        y_if = np.where(any_above, y[np.minimum(idx, NY - 1)], y[-1])
        m = any_above & (idx > 0)
        rows = idx[m] - 1
        c0v = c[rows, jj[m]]; c1v = c[idx[m], jj[m]]
        fr = -c0v / (c1v - c0v)
        y_if[m] = y[rows] + fr * (y[idx[m]] - y[rows])
        a_cont = float((2.0 * dx / LX) * ((y_if - y0) @ ck))
        crest = float(y_if.max() - y0)
        tau = w0 * t
        a_ref = float(np.interp(tau, ref_tau, ref_amp))
        ts.append(t); taus.append(tau)
        a_vols.append(a_vol); a_conts.append(a_cont); crests.append(crest)
        a_refs.append(a_ref)
    ts = np.array(ts); taus = np.array(taus)
    a_vols = np.array(a_vols); a_conts = np.array(a_conts)
    crests = np.array(crests); a_refs = np.array(a_refs)
    t_end = float(ts[-1])
    print(f"{len(pln_files)} planes, t_end={t_end:.2f}, tau_end={taus[-1]:.3f}")
    print(f"a_vol  t=0: {a_vols[0]:+.6e} (a0={a0:g}, ic err {abs(a_vols[0]-a0)/a0:.2e} of a0)")
    print(f"a_cont t=0: {a_conts[0]:+.6e};  crest t=0: {crests[0]:+.6e}")

    # ---------- window metrics vs oracle ----------
    win = (taus >= tau_min) & (taus <= tau_max)
    nw = int(win.sum())
    if nw < 2:
        print(f"HARD CHECK FAIL: only {nw} planes in tau window "
              f"[{tau_min}, {tau_max}]"); sys.exit(2)

    def win_metrics(a_meas):
        d = np.abs(a_meas[win]) - a_refs[win]
        rms_abs = float(np.sqrt(np.mean(d ** 2)) / a0)
        rms_rel = float(np.sqrt(np.sum(d ** 2) / np.sum(a_refs[win] ** 2)))
        max_abs = float(np.max(np.abs(d)) / a0)
        return rms_abs, rms_rel, max_abs

    rms_abs_vol, rms_rel_vol, max_abs_vol = win_metrics(a_vols)
    rms_abs_cont, _, max_abs_cont = win_metrics(a_conts)
    rms_abs_cr, _, max_abs_cr = win_metrics(crests)
    print(f"window tau [{tau_min}, {tau_max}], {nw} planes:")
    print(f"  a_vol : rms {rms_abs_vol:.3e}*a0  max {max_abs_vol:.3e}*a0  "
          f"rmsRel {rms_rel_vol:.3e}   (primary)")
    print(f"  a_cont: rms {rms_abs_cont:.3e}*a0  max {max_abs_cont:.3e}*a0  (reported)")
    print(f"  crest : rms {rms_abs_cr:.3e}*a0  max {max_abs_cr:.3e}*a0  (reported)")

    # ---------- damping fit over the gate window (gate metric damping_fit_ratio) ----------
    # Same extraction as case4_capwave/plot_case4_figures.py: clean-interior-extrema
    # log-decrement with the truncation guard; measured side restricted to the gate
    # window tau in [tau_min, tau_max], oracle side on its own full-table segmentation
    # (identical clean peaks; the figure script's guard drops only the >25 table tail).
    sys.path.insert(0, str(Path(__file__).resolve().parent / "case4_capwave"))
    import plot_case4_figures as p4
    tw = taus[win]; aw = a_vols[win]
    xs_fit = p4.crossings(tw.tolist(), aw.tolist())
    _, pa_fit, _drop = p4.seg_peaks(tw.tolist(), aw.tolist(), xs_fit, float(tw[-1]))
    delta_fit = p4.log_decrement(pa_fit)
    oxs_fit = p4.oracle_crossings(ref_tau, ref_amp, a0)
    obl = [0.0] + list(oxs_fit) + [float(ref_tau[-1])]
    opt, opa = [], []
    for k in range(len(obl) - 1):
        m = (ref_tau >= obl[k] - 1e-12) & (ref_tau <= obl[k + 1] + 1e-12)
        if m.any():
            i = int(np.argmax(ref_amp[m]))
            opt.append(float(ref_tau[m][i])); opa.append(float(ref_amp[m][i]))
    if opt and abs(opt[-1] - float(ref_tau[-1])) <= 1e-12:
        opt.pop(); opa.pop()
    delta_ref = p4.log_decrement(opa)
    damping_fit_ratio = float(delta_fit / delta_ref)
    print(f"  damping fit (window tau [{tau_min}, {tau_max}]): "
          f"delta_fit {delta_fit:.6f} vs oracle {delta_ref:.6f} "
          f"-> damping_fit_ratio {damping_fit_ratio:.6f}")

    # ---------- ledgers / drifts ----------
    tsY, ycg, vol = np.loadtxt(DATA / "ycg.txt", unpack=True)
    _D = np.loadtxt(DATA / "diag_v_int.txt")
    td_, umax, Ifrac, Mw = _D[:, 0], _D[:, 1], _D[:, 3], _D[:, 6]
    finite_all &= bool(np.all(np.isfinite(np.concatenate([tsY, ycg, vol, td_, umax, Ifrac, Mw]))))
    if hard.get("all_finite", False) and not finite_all:
        print("HARD CHECK FAIL: non-finite values in outputs"); sys.exit(2)
    ledg = float(abs(np.polyfit(td_, Mw, 1)[0]) * 10.0 / Mw[0] * 100.0)
    volume_rel_drift_abs = abs(float((vol[-1] - vol[0]) / vol[0]))
    cg_abs_drift = abs(float(ycg[-1] - ycg[0]))
    print(f"ledger {ledg:.4f}%/10t; V rel drift {volume_rel_drift_abs:.3e}; "
          f"cg drift {cg_abs_drift:.3e}; max umax {umax.max():.4e}; "
          f"Ifrac range [{Ifrac.min():.6f}, {Ifrac.max():.6f}]")

    # ---------- amplitude table + plot ----------
    with open(DATA / "case4_amplitude.txt", "w") as f:
        f.write("# t, tau, a_vol, a_cont, crest, |a|_ref (code units)\n")
        for i in range(len(ts)):
            f.write(f"{ts[i]:.6f} {taus[i]:.8f} {a_vols[i]:.10e} "
                    f"{a_conts[i]:.10e} {crests[i]:.10e} {a_refs[i]:.10e}\n")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(taus, a_vols / a0, ".", ms=3, label="a_vol (primary)")
    ax[0].plot(taus, a_conts / a0, ".", ms=3, alpha=0.5, label="a_cont")
    ax[0].plot(ref_tau, ref_amp / a0, "k-", lw=1.2, label="oracle |a|")
    ax[0].set_xlabel(r"$\tau=\omega_0 t$"); ax[0].set_ylabel(r"$a/a_0$")
    ax[0].set_title("modal amplitude vs Prosperetti oracle"); ax[0].legend()
    ax[1].semilogy(taus, np.abs(a_vols) / a0, ".", ms=3, label="|a_vol|")
    ax[1].semilogy(ref_tau, ref_amp / a0, "k-", lw=1.2, label="oracle |a|")
    ax[1].set_xlabel(r"$\tau$"); ax[1].set_ylabel(r"$|a|/a_0$")
    ax[1].set_title("decay envelope"); ax[1].legend()
    fig.tight_layout(); fig.savefig(DATA / "case4_amplitude.png", dpi=150); plt.close(fig)

    metrics = {
        "a_vol_rms_abs_over_a0": rms_abs_vol,
        "a_vol_rms_rel": rms_rel_vol,
        "a_vol_max_abs_over_a0": max_abs_vol,
        "a_vol_ic_abs_err_over_a0": abs(float(a_vols[0] - a0)) / a0,
        "a_cont_rms_abs_over_a0": rms_abs_cont,
        "a_cont_max_abs_over_a0": max_abs_cont,
        "crest_rms_abs_over_a0": rms_abs_cr,
        "crest_max_abs_over_a0": max_abs_cr,
        "M_int_w_rel_drift_pct_per_10t": ledg,
        "Ifrac_abs_max": float(np.max(np.abs(Ifrac - 1.0))),
        "damping_delta_fit": float(delta_fit),
        "damping_delta_fit_ref": float(delta_ref),
        "damping_fit_ratio": damping_fit_ratio,
        "umax_max": float(umax.max()),
        "volume_rel_drift_abs": volume_rel_drift_abs,
        "cg_abs_drift": cg_abs_drift,
    }

    print(f"validation case: {case['name']}")
    allpass = True
    for kk, spec in case["oracle"].items():
        v = metrics[kk]
        if "is_true" in spec:
            ok = bool(v) == bool(spec["is_true"])
        elif "band" in spec:
            ok = bool(np.isfinite(v)) and spec["band"][0] <= v <= spec["band"][1]
        elif "min" in spec:
            ok = bool(np.isfinite(v)) and v >= spec["min"]
        elif "max" in spec:
            ok = bool(np.isfinite(v)) and v <= spec["max"]
        else:
            ok = abs(v - spec["expected"]) <= spec["abs_tol"]
        allpass &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {kk}: {v:.4e} vs {spec}")
    rep = case.get("reported_not_gated", {})
    if rep:
        print("reported (not gated): " + (rep.get("note", "") or ""))
        for kk in rep:
            if kk in metrics and kk != "note":
                print(f"  {kk}: {metrics[kk]:.4e}")
    metrics_out = {"case": case["name"], "t_end": t_end, "metrics": metrics,
                   "oracle_pass": bool(allpass)}
    with open(DATA / "metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    print("ORACLE:", "PASS" if allpass else "FAIL")
    sys.exit(0 if allpass else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, help="case JSON file")
    ap.add_argument("--data", required=True, help="run output directory")
    ap.add_argument("--reference", default=None,
                    help="metrics JSON with reference values (default: case's 'reference' block)")
    args = ap.parse_args()

    case_path = Path(args.case).resolve()
    case = json.load(open(case_path))
    if case.get("case_type") == "yl_equilibrium":
        run_case2(case, case_path, args)
        return
    if case.get("case_type") == "detachment_rise":
        run_case3(case, case_path, args)
        return
    if case.get("case_type") == "capwave":
        run_case4(case, case_path, args)
        return
    DATA = Path(args.data)
    ri = case["runtime_input"]
    ct = case["compile_time"]
    TH_S = float(ri["th_s"])
    NY = int(ct["grid"]["NY"]); NX = int(ct["grid"]["NX"]); NZ = int(ct["grid"]["NZ"])
    NXP = 3 * NX // 2
    LX, LY, LZ = (float(ct["domain"][k]) for k in ("LX", "LY", "LZ"))
    RAD = float(ct["Rad"])

    # ---------- hard checks: the small files analysis needs must exist ----------
    # (the full run output incl. the big .bin restart fields is checked by run_case.py)
    hard = case.get("hard_checks", {})
    need = [f for f in hard.get("files", []) if not f.endswith(".bin")]
    need += ["ycg.txt", "diag_v_int.txt"] if "ycg.txt" not in need else []
    missing = [f for f in need if not (DATA / f).exists()]
    if not list(DATA.glob("pln_*.bin")):
        missing.append("pln_*.bin")
    if missing:
        print("HARD CHECK FAIL: missing files:", missing)
        sys.exit(2)

    # ---------- grid ----------
    y = LY * 0.5 * (1.0 - np.cos(np.pi * np.arange(NY) / (NY - 1)))  # Chebyshev, p_y=0
    x = LX * (np.arange(NXP) / NXP - 0.5)

    # ---------- last plane cut = end of run ----------
    pln_files = sorted(DATA.glob("pln_*.bin"), key=lambda p: float(p.stem.split("_")[1]))
    if not pln_files:
        print("HARD CHECK FAIL: no pln_*.bin in", DATA); sys.exit(2)
    pln_last = pln_files[-1]
    t_end = float(pln_last.stem.split("_")[1])
    c = np.fromfile(pln_last, dtype=np.float32).reshape(NY, NXP)
    print(f"loaded {pln_last.name} (t={t_end}), c range [{c.min():.3f}, {c.max():.3f}]")

    # ---------- theoretical spherical cap (a priori, from the IC formulas) ----------
    an_rd = np.deg2rad(TH_S - 90.0)
    sn = np.sin(an_rd); fc = 1.0 - sn
    Rd = RAD * (2.0 / (fc * fc * (3.0 - fc))) ** (1.0 / 3.0)
    hg = -Rd * sn
    xc = np.sqrt(Rd**2 - hg**2)
    h_max = hg + Rd
    th_c = np.linspace(0, 2 * np.pi, 720)
    x_circ = Rd * np.cos(th_c); y_circ = hg + Rd * np.sin(th_c)
    L = 1.2; ang = np.deg2rad(TH_S)
    x_rayR = np.array([xc, xc + L * np.cos(ang)]);  y_rayR = np.array([0.0, L * np.sin(ang)])
    x_rayL = np.array([-xc, -xc - L * np.cos(ang)]); y_rayL = np.array([0.0, L * np.sin(ang)])
    print(f"theory: Rd={Rd:.6f}, hg={hg:.6f}, x_c={xc:.6f}, h_max={h_max:.6f}")

    # ---------- colormap with theory overlays ----------
    fig, ax = plt.subplots(figsize=(9, 5.5))
    pc = ax.pcolormesh(x, y, c, shading="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(pc, ax=ax, label="phase field c")
    ax.plot(x_circ, y_circ, "k-", lw=2.2, label="theoretical circle (spherical cap)")
    ax.plot(x_rayR, y_rayR, "g--", lw=2.2, label=f"theoretical contact angle = {TH_S:.0f} deg")
    ax.plot(x_rayL, y_rayL, "g--", lw=2.2)
    ax.axhline(0.0, color="0.4", lw=0.8)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(loc="upper right")
    ax.set_title(f"{case['name']}  (t={t_end})  th_s={TH_S:.0f} deg")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(DATA / "phasefield_colormap.png", dpi=150)
    plt.close(fig)

    # ---------- measured interface (c=0) ----------
    y_if = np.full(NXP, np.nan)
    for j in range(NXP):
        col = c[:, j]
        above = col > 0.0
        cross = np.where(above[:-1] != above[1:])[0]
        if len(cross) == 0:
            continue
        k = cross[-1]
        y0, y1 = y[k], y[k + 1]; c0, c1 = col[k], col[k + 1]
        y_if[j] = y0 + (0.0 - c0) * (y1 - y0) / (c1 - c0)
    valid = ~np.isnan(y_if)

    # ---------- circle fit -> measured contact angle ----------
    m_all = valid & (np.abs(x) <= xc)
    X, Y = x[m_all], y_if[m_all]
    A = np.column_stack([X, Y, np.ones_like(X)])
    sol, *_ = np.linalg.lstsq(A, X**2 + Y**2, rcond=None)
    x0, y0 = sol[0] / 2.0, sol[1] / 2.0
    R_fit = np.sqrt(sol[2] + x0**2 + y0**2)
    xc_fit = np.sqrt(max(R_fit**2 - y0**2, 0.0))
    ang_circ = float(np.rad2deg(np.arctan2(xc_fit, y0)))
    print(f"circle fit: center=({x0:.5f},{y0:.5f}), R={R_fit:.5f} -> angle {ang_circ:.3f} deg "
          f"(theory {TH_S:.3f}, diff {ang_circ - TH_S:+.3f})")

    # ---------- L2 of interface vs circle, normalized by h_max ----------
    in_cap = valid & (np.abs(x) <= xc)
    x_in = x[in_cap]
    diff = y_if[in_cap] - (hg + np.sqrt(Rd**2 - x_in**2))
    L2 = float(np.sqrt(np.trapz(diff**2, x_in)))
    L2_norm = L2 / h_max
    print(f"L2/h_max = {L2_norm:.6e}  (max |diff| = {np.max(np.abs(diff)):.3e})")

    # ---------- plane mass check ----------
    pln0 = DATA / "pln_0.00.bin"
    if pln0.exists():
        c0 = np.fromfile(pln0, dtype=np.float32).reshape(NY, NXP)
        dx = LX / NXP; dy = np.gradient(y)
        m0 = float(np.sum((c0 + 1.0) / 2.0 * dx * dy[:, None]))
        m1 = float(np.sum((c + 1.0) / 2.0 * dx * dy[:, None]))
        print(f"plane mass: t=0 {m0:.6f} | t={t_end} {m1:.6f} (rel {(m1-m0)/m0:+.2e})")

    # ---------- ycg time series ----------
    ycg_file = next(DATA.glob("ycg*.txt"))
    ts, ycg, vol = np.loadtxt(ycg_file, unpack=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ts, ycg, "o-")
    ax[0].set_xlabel("t"); ax[0].set_ylabel(r"$\langle y\rangle$ of drop")
    ax[0].set_title(f"center of gravity (drift {ycg[-1]-ycg[0]:+.2e})")
    ax[1].plot(ts, vol / vol[0], "o-"); ax[1].axhline(1.0, color="k", ls=":")
    ax[1].set_xlabel("t"); ax[1].set_ylabel(r"$V(t)/V(0)$")
    ax[1].set_title(f"drop volume (rel drift {(vol[-1]-vol[0])/vol[0]:+.2e})")
    fig.tight_layout(); fig.savefig(DATA / "ycg_timeseries.png", dpi=150); plt.close(fig)
    print(f"ycg rows: {len(ts)}; cg drift {ycg[-1]-ycg[0]:+.3e}; V rel drift {(vol[-1]-vol[0])/vol[0]:+.3e}")

    # ---------- spurious-current diagnostics ----------
    diag_file = DATA / "diag_v_int.txt"
    _D = np.loadtxt(diag_file)          # cols 1-4 are t, umax, u_int_rms, Ifrac in every diag layout
    dt_, umax_cap, urms_cap, Ifrac = _D[:, 0], _D[:, 1], _D[:, 2], _D[:, 3]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].semilogy(dt_, umax_cap, "o-")
    ax[0].set_xlabel("t"); ax[0].set_ylabel(r"$u_{max}\sqrt{We}$"); ax[0].set_title("umax_cap")
    ax[1].semilogy(dt_, urms_cap, "o-")
    ax[1].set_xlabel("t"); ax[1].set_ylabel(r"$u_{int,rms}\sqrt{We}$"); ax[1].set_title("u_int_rms_cap")
    ax[2].plot(dt_, Ifrac, "o-"); ax[2].axhline(1.0, color="k", ls=":")
    ax[2].set_xlabel("t"); ax[2].set_ylabel(r"$I_0/I_0(t_0)$"); ax[2].set_title("Ifrac")
    fig.tight_layout(); fig.savefig(DATA / "diag_spurious_currents.png", dpi=150); plt.close(fig)
    print(f"diag rows: {len(dt_)}; max umax_cap {umax_cap.max():.3e}; max u_int_rms_cap {urms_cap.max():.3e}; "
          f"Ifrac in [{Ifrac.min():.6f}, {Ifrac.max():.6f}]")

    # ---------- metrics ----------
    settled = dt_ > case["oracle"].get("Ifrac_abs_drift_settled", {}).get("settled_after_fraction", 0.5) * dt_[-1]
    metrics = {
        "contact_angle_circle_fit_deg": ang_circ,
        "circle_L2_over_hmax": L2_norm,
        "umax_cap": float(umax_cap.max()),
        "u_int_rms_cap": float(urms_cap.max()),
        "Ifrac_abs_max": float(np.max(np.abs(Ifrac - 1.0))),
        "Ifrac_abs_drift_settled": float(np.max(np.abs(Ifrac[settled] - 1.0))),
        "volume_rel_drift_abs": abs(float((vol[-1] - vol[0]) / vol[0])),
        "cg_abs_drift": abs(float(ycg[-1] - ycg[0])),
    }

    # ---------- hard check: all finite ----------
    if hard.get("all_finite", False):
        vals = np.concatenate([c.ravel(), ycg, vol, dt_, umax_cap, urms_cap, Ifrac])
        if not np.all(np.isfinite(vals)):
            print("HARD CHECK FAIL: non-finite values in outputs")
            sys.exit(2)

    # ---------- oracle ----------
    orc = case["oracle"]
    print(f"validation case: {case['name']}")
    allpass = True
    for k, spec in orc.items():
        v = metrics[k]
        if "expected" in spec:
            ok = abs(v - spec["expected"]) <= spec["abs_tol"]
            detail = f"{v:.4f} vs expected {spec['expected']} +/- {spec['abs_tol']}"
        else:
            ok = v <= spec["max"]
            detail = f"{v:.3e} <= {spec['max']:.1e}"
        allpass &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}: {detail}")

    # ---------- reference comparison ----------
    ref = None
    if args.reference:
        ref = json.load(open(args.reference))
    elif "reference" in case:
        ref = case["reference"]
    if ref:
        print("vs reference:")
        for k, v in metrics.items():
            if k in ref:
                print(f"  {k}: {v:.6e}  (ref {ref[k]:.6e}, delta {v - ref[k]:+.3e})")

    metrics_out = {"case": case["name"], "t_end": t_end, "metrics": metrics,
                   "oracle_pass": bool(allpass)}
    with open(DATA / "metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    print("ORACLE:", "PASS" if allpass else "FAIL")
    sys.exit(0 if allpass else 1)


if __name__ == "__main__":
    main()
