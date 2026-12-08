#!/usr/bin/env python3
"""
Publication figures for the case-4 capillary-wave validation (validation.tex).

Modes:
  cfield   : phase-field snapshots zoomed on the interface (initial crest,
             first trough, second crest, final plane) with the c = 0 contour,
             plus the extracted interface shapes eta(x) showing the decaying
             mode against the analytic a0*cos(kx).
  fit      : the modal-amplitude data with the frequency and damping
             extraction made explicit:
               - signed amplitude with measured and oracle zero crossings
                 (mean half-period -> oscillation frequency, omega/pi),
               - per-half-period peaks with fitted exponential envelopes
                 (log-decrement -> damping),
               - progressive lag of measured crossings against the oracle.
  overlay  : |a_vol|/a0 for several runs, each with its oracle curve
             (gate arms A/B/C, or the Cn convergence family).

Usage (run from the validation/ directory):
  python case4_capwave/plot_case4_figures.py cfield --case case4_capwave/case4_gate_armA.json --data <run-dir>
  python case4_capwave/plot_case4_figures.py fit    --case case4_capwave/case4_gate_armA.json --data <run-dir>
  python case4_capwave/plot_case4_figures.py overlay --runs "A:case4_capwave/case4_gate_armA.json:<dirA>" \
                                                     --runs "B:case4_capwave/case4_gate_armB.json:<dirB>"

Outputs default to case4_capwave/reference/<case-stem>/case4_{cfield,fit,overlay}.png.

Conventions mirror analysis.py exactly (plane reading, interface extraction,
y-grid blend, oracle loading).  The extraction math (crossings, half-periods,
log-decrement, oracle-crossing parabola) was validated against a pure-stdlib
twin on synthetic data with closed-form answers before first use.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec


# ----------------------------------------------------------------- case loading

def load_case(case_path):
    case_path = Path(case_path)
    case = json.loads(case_path.read_text())
    dsg = case["design"]
    ct = case["compile_time"]
    NY = int(ct["grid"]["NY"]); NX = int(ct["grid"]["NX"])
    NXP = 3 * NX // 2
    LX, LY = float(ct["domain"]["LX"]), float(ct["domain"]["LY"])
    a0 = float(dsg["a0"])
    p_y = float(dsg.get("p_y", 0.0))
    dt_pln = float(dsg.get("dt_pln", case.get("runtime_input", {}).get("dt_pln", 0.0)))
    tau_min = float(dsg.get("tau_min", 0.0))
    tau_max = float(dsg.get("tau_max", 25.0))

    ref_path = case_path.resolve().parent / dsg["reference_curve"]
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
        print(f"HARD FAIL: reference curve {ref_path} lacks omega0 header or data")
        sys.exit(2)
    if "omega0_expected" in dsg:
        w0_exp = float(dsg["omega0_expected"])
        if abs(w0 - w0_exp) > 1e-6 * w0_exp:
            print(f"HARD FAIL: reference omega0 {w0:.12g} != design {w0_exp:.12g}")
            sys.exit(2)
    return {
        "stem": case_path.stem, "case": case, "NY": NY, "NX": NX, "NXP": NXP,
        "LX": LX, "LY": LY, "a0": a0, "p_y": p_y, "dt_pln": dt_pln,
        "tau_min": tau_min, "tau_max": tau_max,
        "w0": w0,
        "ref_tau": np.array(ref_tau), "ref_amp": np.array(ref_amp),
        "ref_path": ref_path,
    }


def y_grid(NY, LY, p_y):
    # mirrors mod_compFD.cu / analysis.py exactly
    iy = np.arange(NY)
    return LY * 0.5 * (2.0 * (1.0 - p_y) * (0.5 - 0.5 * np.cos(np.pi * iy / (NY - 1)))
                       + 2.0 * p_y * iy / (NY - 1))


# ------------------------------------------------------- extraction (twin-verified)

def crossings(tau, a):
    """Zero crossings of signed a(tau), linear interpolation (twin A)."""
    xs = []
    for i in range(len(a) - 1):
        a0, a1 = a[i], a[i + 1]
        if a0 == 0.0:
            if not xs or xs[-1] != tau[i]:
                xs.append(tau[i])
        elif (a0 < 0.0) != (a1 < 0.0):
            xs.append(tau[i] + (0.0 - a0) / (a1 - a0) * (tau[i + 1] - tau[i]))
    return xs


def seg_peaks(tau, a, xs, tau_end):
    """Peak of |a| per segment bounded by crossings and window ends (twin B).

    A final-segment peak whose maximum sits on the very last sample is a
    truncation artifact (the run ended before that extremum completed) and
    is dropped; the returned `dropped` is (tau, |a|) or None.  The
    first-segment peak at tau[0] is genuine (the IC crest) and is kept.
    """
    bounds = [tau[0]] + list(xs) + [tau_end]
    pks_t, pks_a = [], []
    i0 = 0
    for k in range(len(bounds) - 1):
        lo, hi = bounds[k], bounds[k + 1]
        best_i, best_v = None, -1.0
        i = i0
        while i < len(tau) and tau[i] <= hi + 1e-12:
            if tau[i] >= lo - 1e-12:
                v = abs(a[i])
                if v > best_v:
                    best_v, best_i = v, i
            i += 1
        i0 = max(i0, i - 1) if i > 0 else i0
        if best_i is not None:
            pks_t.append(tau[best_i]); pks_a.append(best_v)
    dropped = None
    if pks_t and abs(pks_t[-1] - tau[-1]) <= 1e-12:
        dropped = (pks_t.pop(), pks_a.pop())
    return pks_t, pks_a, dropped


def lsq(x, y):
    """Least-squares straight line; returns (slope, intercept)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = len(x)
    mx, my = x.mean(), y.mean()
    den = np.sum((x - mx) ** 2)
    if den == 0.0:
        return 0.0, my
    slope = np.sum((x - mx) * (y - my)) / den
    return float(slope), float(my - slope * mx)


def log_decrement(pks_a):
    """Damping per half-period: LSQ slope of ln(peak_k) vs k (twin B)."""
    n = len(pks_a)
    if n < 2:
        return float("nan")
    lna = np.log(np.asarray(pks_a, float))
    slope, _ = lsq(list(range(n)), lna)
    return -slope


def oracle_crossings(ref_tau, ref_amp, a0):
    """Oracle zero crossings from its |a| table: local minima below 5% of a0,
    refined by a parabola through the bracketing samples (twin C)."""
    rt = ref_tau.tolist(); ra = ref_amp.tolist()
    xs = []
    h = rt[1] - rt[0]
    for i in range(1, len(ra) - 1):
        if ra[i] < ra[i - 1] and ra[i] <= ra[i + 1] and ra[i] < 0.05 * a0:
            den = ra[i - 1] - 2.0 * ra[i] + ra[i + 1]
            off = 0.0 if den >= 0.0 else 0.5 * h * (ra[i - 1] - ra[i + 1]) / den
            xs.append(rt[i] + off)
    return xs


def signed_oracle(ref_tau, ref_amp, oxs):
    """Signed oracle for plotting: sign alternates at its own crossings."""
    seg = np.zeros_like(ref_tau, dtype=int)
    for x in oxs:
        seg[ref_tau >= x] += 1
    return ref_amp * (1.0 - 2.0 * (seg % 2))


# ------------------------------------------------------------- data loading

def load_amp(data):
    data = Path(data)
    tab = np.loadtxt(data / "case4_amplitude.txt")
    if tab.ndim == 1:
        tab = tab[None, :]
    return {
        "data": data,
        "t": tab[:, 0], "tau": tab[:, 1], "a_vol": tab[:, 2],
        "a_cont": tab[:, 3], "crest": tab[:, 4], "a_ref": tab[:, 5],
    }


def load_planes(cs, data):
    """Plane files, cadence-checked, 1:1 with amplitude-table rows."""
    data = Path(data)
    pln_files = sorted(data.glob("pln_*.bin"),
                       key=lambda p: float(p.stem.split("_")[1]))
    dt_pln = cs["dt_pln"]
    if dt_pln <= 0.0:
        print("HARD FAIL: dt_pln unknown; needed for plane cadence")
        sys.exit(2)
    t_off = float(pln_files[0].stem.split("_")[1])
    for i, p in enumerate(pln_files):
        t = t_off + i * dt_pln
        if abs(t - float(p.stem.split("_")[1])) > 0.0051:
            print(f"HARD FAIL: {p.name}: not a uniform dt_pln={dt_pln} sequence")
            sys.exit(2)
    return pln_files


def read_plane(path, NY, NXP):
    return np.fromfile(path, dtype=np.float32).reshape(NY, NXP)


def interface_y(c, y):
    """First c = 0 crossing per column from the bottom (mirrors analysis.py)."""
    above = c > 0.0
    any_above = above.any(axis=0)
    idx = np.argmax(above, axis=0)
    y_if = np.where(any_above, y[np.minimum(idx, len(y) - 1)], y[-1])
    m = any_above & (idx > 0)
    rows = idx[m] - 1
    jj = np.arange(c.shape[1])
    c0v = c[rows, jj[m]]; c1v = c[idx[m], jj[m]]
    fr = -c0v / (c1v - c0v)
    y_if[m] = y[rows] + fr * (y[idx[m]] - y[rows])
    return y_if


# ------------------------------------------------------------------- summaries

def extraction_summary(cs, amp, label=""):
    """All numbers printed for verification (FIT SUMMARY block)."""
    a0 = cs["a0"]; tau = amp["tau"]; a_vols = amp["a_vol"]
    tl, al = tau.tolist(), a_vols.tolist()
    xs = crossings(tl, al)
    hps = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
    mean_hp = sum(hps) / len(hps) if hps else float("nan")
    oxs = oracle_crossings(cs["ref_tau"], cs["ref_amp"], a0)
    ohps = [oxs[i + 1] - oxs[i] for i in range(len(oxs) - 1)]
    mean_ohp = sum(ohps) / len(ohps) if ohps else float("nan")
    pt, pa, pk_drop = seg_peaks(tl, al, xs, tl[-1])
    delta_m = log_decrement(pa)
    # oracle peaks on its own segmentation
    obl = [0.0] + list(oxs) + [float(cs["ref_tau"][-1])]
    rt = cs["ref_tau"]; ra = cs["ref_amp"]
    opt, opa = [], []
    for k in range(len(obl) - 1):
        m = (rt >= obl[k] - 1e-12) & (rt <= obl[k + 1] + 1e-12)
        if m.any():
            i = int(np.argmax(ra[m]))
            opt.append(float(rt[m][i])); opa.append(float(ra[m][i]))
    # truncation guard, oracle side: a final-segment "peak" sitting on the
    # very last table sample means the true crest lies beyond the table.
    ora_drop = None
    if opt and abs(opt[-1] - float(rt[-1])) <= 1e-12:
        ora_drop = (opt.pop(), opa.pop())
    delta_o = log_decrement(opa)
    n_pairs = min(len(xs), len(oxs))
    lags = [xs[k] - oxs[k] for k in range(n_pairs)]
    win = (tau >= cs["tau_min"]) & (tau <= cs["tau_max"])
    d = np.abs(a_vols[win]) - amp["a_ref"][win]
    rms_abs = float(np.sqrt(np.mean(d ** 2)) / a0)
    print(f"FIT SUMMARY{label} case={cs['stem']} data={amp['data']}")
    print(f"  planes: {len(tau)}, tau_end={tau[-1]:.4f}")
    print(f"  window rms (recomputed): {rms_abs:.10e}*a0")
    print(f"  crossings (tau): " + " ".join(f"{v:.4f}" for v in xs))
    print(f"  half-periods: " + " ".join(f"{v:.4f}" for v in hps))
    print(f"  mean half-period: {mean_hp:.6f}  ->  omega/omega0 = pi/mean = "
          f"{np.pi / mean_hp:.6f}")
    print(f"  oracle crossings: " + " ".join(f"{v:.4f}" for v in oxs))
    print(f"  oracle mean half-period: {mean_ohp:.6f}  ->  omega_ora/omega0 = "
          f"{np.pi / mean_ohp:.6f}")
    print(f"  lags vs oracle: " + " ".join(f"{v:+.4f}" for v in lags))
    print(f"  peaks (tau, |a|/a0): " +
          " ".join(f"({t:.3f},{p / a0:+.4f})" for t, p in zip(pt, pa)))
    if pk_drop is not None:
        print(f"  (final measured peak at tau={pk_drop[0]:.3f} dropped: "
              "run ended before that extremum completed)")
    if ora_drop is not None:
        print(f"  (final oracle peak at tau={ora_drop[0]:.3f} dropped: "
              "reference table ends before that extremum completes)")
    print(f"  delta_meas/hp (LSQ): {delta_m:.6f}  (per-hp ratio {np.exp(-delta_m):.4f})")
    print(f"  delta_ora/hp  (LSQ): {delta_o:.6f}  (per-hp ratio {np.exp(-delta_o):.4f})")
    if len(pa) >= 1 and len(opa) >= 1:
        ratios = [pa[i] / opa[i] for i in range(min(len(pa), len(opa)))]
        print(f"  peak ratio |a_vol|/|a_ref|: " +
              " ".join(f"{r:.4f}" for r in ratios))
    return {
        "xs": xs, "hps": hps, "mean_hp": mean_hp, "oxs": oxs, "ohps": ohps,
        "mean_ohp": mean_ohp, "pt": pt, "pa": pa, "delta_m": delta_m,
        "opt": opt, "opa": opa, "delta_o": delta_o, "lags": lags,
        "rms_abs": rms_abs, "pk_drop": pk_drop, "ora_drop": ora_drop,
    }


def default_out(cs, name):
    out_dir = Path(__file__).resolve().parent / "reference" / cs["stem"]
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"case4_{name}.png"


# ------------------------------------------------------------------------- cfield

def mode_cfield(args):
    cs = load_case(args.case)
    amp = load_amp(args.data)
    y = y_grid(cs["NY"], cs["LY"], cs["p_y"])
    x = cs["LX"] * (np.arange(cs["NXP"]) / cs["NXP"] - 0.5)
    k = 2.0 * np.pi / cs["LX"]
    a0 = cs["a0"]; y0 = 0.5 * cs["LY"]
    tau = amp["tau"]

    pln_files = load_planes(cs, args.data)
    if len(pln_files) != len(tau):
        print(f"HARD FAIL: {len(pln_files)} planes but {len(tau)} amplitude rows")
        sys.exit(2)

    ex = extraction_summary(cs, amp)  # also prints the verification block
    xs = ex["xs"]; pt = ex["pt"]
    # snapshot rows: initial crest, first trough, second crest, final plane
    snap_tau = [tau[0]] + [pt[j] for j in range(min(3, len(pt)))] + [float(tau[-1])]
    snap_tau = sorted(set(snap_tau))
    snap_rows = [int(np.searchsorted(tau, st)) for st in snap_tau]

    zoom = 0.3
    iy0 = int(np.searchsorted(y, y0 - zoom))
    iy1 = int(np.searchsorted(y, y0 + zoom, side="right"))

    colors = [plt.cm.viridis(v) for v in np.linspace(0.15, 0.9, len(snap_rows))]
    fig = plt.figure(figsize=(12.5, 6.6))
    gs = gridspec.GridSpec(2, len(snap_rows), height_ratios=[1.35, 1.0],
                           hspace=0.34, wspace=0.10)
    pc = None
    top_axes = []
    for p, row in enumerate(snap_rows):
        ax = fig.add_subplot(gs[0, p])
        top_axes.append(ax)
        c = read_plane(pln_files[row], cs["NY"], cs["NXP"])
        pc = ax.pcolormesh(x, y[iy0:iy1], c[iy0:iy1, :], cmap="RdBu_r",
                           vmin=-1.0, vmax=1.0, shading="auto")
        ax.contour(x, y[iy0:iy1], c[iy0:iy1, :], levels=[0.0],
                   colors="k", linewidths=0.9)
        ax.set_ylim(y0 - zoom, y0 + zoom)
        ax.set_xlim(-cs["LX"] / 2, cs["LX"] / 2)
        ax.set_title(rf"$\tau={tau[row]:.2f}$, $a/a_0={amp['a_vol'][row] / a0:+.2f}$",
                     fontsize=10)
        ax.set_xlabel("$x$", fontsize=9)
        if p == 0:
            ax.set_ylabel("$y$", fontsize=9)
        ax.tick_params(labelsize=8)
    fig.colorbar(pc, ax=top_axes, label="phase field $c$", shrink=0.9,
                 pad=0.015)

    axb = fig.add_subplot(gs[1, :])
    for p, row in enumerate(snap_rows):
        c = read_plane(pln_files[row], cs["NY"], cs["NXP"])
        y_if = interface_y(c, y)
        axb.plot(x, (y_if - y0) / a0, color=colors[p], lw=1.6,
                 label=rf"$\tau={tau[row]:.2f}$")
    axb.plot(x, np.cos(k * x), "k--", lw=1.0, label=r"initial $\cos(kx)/a_0$")
    axb.axhline(0.0, color="0.85", lw=0.6, zorder=0)
    axb.set_xlim(-cs["LX"] / 2, cs["LX"] / 2)
    axb.set_xlabel("$x$")
    axb.set_ylabel(r"interface position $\eta/a_0$")
    axb.set_title("extracted interface shape (first $c=0$ crossing per column)",
                  fontsize=10)
    axb.legend(fontsize=8, ncol=5, loc="upper right")
    fig.suptitle(f"Case 4 ({cs['stem']}): decaying capillary wave in the "
                 r"$\cos(kx)$ mode", fontsize=12)
    out = Path(args.out) if args.out else default_out(cs, "cfield")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"FIGURES DONE: {out}")


# --------------------------------------------------------------------------- fit

def mode_fit(args):
    cs = load_case(args.case)
    amp = load_amp(args.data)
    a0 = cs["a0"]; tau = amp["tau"]; a_vols = amp["a_vol"]
    rt = cs["ref_tau"]; ra = cs["ref_amp"]
    ex = extraction_summary(cs, amp)
    xs, oxs = ex["xs"], ex["oxs"]
    pt, pa, opt, opa = ex["pt"], ex["pa"], ex["opt"], ex["opa"]
    mean_hp = ex["mean_hp"]; mean_ohp = ex["mean_ohp"]
    delta_m, delta_o = ex["delta_m"], ex["delta_o"]

    fig = plt.figure(figsize=(11.5, 8.0))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 1.0], hspace=0.34,
                           wspace=0.27)

    # --- panel 1: signed amplitude + crossings (frequency extraction)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(tau, a_vols / a0, color="#1f77b4", lw=1.0,
             label=r"measured $a_{vol}/a_0$")
    s_ora = signed_oracle(rt, ra, oxs)
    ax1.plot(rt, s_ora / a0, color="0.35", lw=1.2, ls="--",
             label=r"oracle (signed)")
    ax1.plot(xs, np.zeros(len(xs)), "o", ms=6, mfc="none", mec="crimson",
             mew=1.4, label="measured zero crossings", zorder=5)
    ax1.plot(oxs, np.zeros(len(oxs)), "x", ms=6, color="0.25",
             label="oracle zero crossings", zorder=5)
    ax1.set_xlim(0.0, float(tau[-1]))
    ax1.set_xlabel(r"$\tau=\omega_0 t$")
    ax1.set_ylabel(r"$a/a_0$")
    ax1.set_title("signed modal amplitude: zero crossings give the half-period "
                  r"$\Delta\tau$ and hence $\omega/\omega_0=\pi/\langle\Delta\tau\rangle$",
                  fontsize=10)
    ax1.text(0.99, 0.97,
             rf"measured: $\langle\Delta\tau\rangle={mean_hp:.3f}$"
             rf"$\ \Rightarrow\ \omega/\omega_0={np.pi / mean_hp:.4f}$" + "\n" +
             rf"oracle:    $\langle\Delta\tau\rangle={mean_ohp:.3f}$"
             rf"$\ \Rightarrow\ \omega/\omega_0={np.pi / mean_ohp:.4f}$",
             transform=ax1.transAxes, ha="right", va="top", fontsize=9,
             bbox=dict(boxstyle="round", fc="wheat", alpha=0.5))
    ax1.legend(fontsize=8, loc="upper right", bbox_to_anchor=(0.99, 0.80))

    # --- panel 2: |a| with peaks + fitted envelopes (damping extraction)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.semilogy(tau, np.abs(a_vols) / a0, ".", ms=2.5, color="#1f77b4",
                 label=r"measured $|a_{vol}|/a_0$")
    ax2.semilogy(rt, ra / a0, "k-", lw=1.1, label=r"oracle $|a|/a_0$")
    pa_a = np.array(pa) / a0; pt_a = np.array(pt)
    ax2.semilogy(pt_a, pa_a, "o", ms=6, mfc="none", mec="crimson", mew=1.4,
                 label="measured peaks", zorder=5)
    slope_m, b_m = lsq(pt_a, np.log(pa_a))
    tgrid = np.linspace(0.0, float(tau[-1]), 200)
    ax2.semilogy(tgrid, np.exp(b_m + slope_m * tgrid), "r--", lw=1.2,
                 label=r"fit $e^{-\delta_{m}\tau/\Delta\tau}$")
    opa_a = np.array(opa) / a0; opt_a = np.array(opt)
    ax2.semilogy(opt_a, opa_a, "s", ms=5, mfc="none", mec="0.3", mew=1.2,
                 label="oracle peaks", zorder=5)
    slope_o, b_o = lsq(opt_a, np.log(opa_a))
    ax2.semilogy(tgrid, np.exp(b_o + slope_o * tgrid), color="0.3", ls="--",
                 lw=1.2, label=r"fit $e^{-\delta_{o}\tau/\Delta\tau}$")
    ax2.set_xlim(0.0, float(tau[-1]))
    ax2.set_xlabel(r"$\tau$")
    ax2.set_ylabel(r"$|a|/a_0$")
    ax2.set_title("damping from the peak sequence (log-decrement)", fontsize=10)
    ax2.text(0.97, 0.97,
             rf"$\delta_m={delta_m:.4f}$/hp (ratio {np.exp(-delta_m):.4f})" + "\n" +
             rf"$\delta_o={delta_o:.4f}$/hp (ratio {np.exp(-delta_o):.4f})",
             transform=ax2.transAxes, ha="right", va="top", fontsize=9,
             bbox=dict(boxstyle="round", fc="wheat", alpha=0.5))
    ax2.legend(fontsize=7.5, loc="lower left")

    # --- panel 3: progressive lag of measured vs oracle crossings
    ax3 = fig.add_subplot(gs[1, 1])
    ks = np.arange(len(ex["lags"]))
    ax3.plot(ks, ex["lags"], "o", ms=5, color="#1f77b4", label="measured lag")
    if len(ks) >= 2:
        sl, b = lsq(ks, ex["lags"])
        ax3.plot(ks, sl * ks + b, "r--", lw=1.2,
                 label=rf"fit: $+{sl:.4f}\,\tau$/crossing")
    ax3.axhline(0.0, color="0.85", lw=0.6)
    ax3.set_xlabel("crossing index $k$")
    ax3.set_ylabel(r"$\tau_k-\tau_k^{oracle}$")
    ax3.set_title("progressive lag = frequency deficit vs oracle", fontsize=10)
    ax3.legend(fontsize=8)

    fig.suptitle(f"Case 4 ({cs['stem']}): amplitude data with the frequency and "
                 "damping extraction", fontsize=12)
    out = Path(args.out) if args.out else default_out(cs, "fit")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"FIGURES DONE: {out}")


# ----------------------------------------------------------------------- overlay

def mode_overlay(args):
    runs = []
    for spec in args.runs:
        label, case_p, data_p = spec.split(":")
        runs.append((label, load_case(case_p), load_amp(data_p)))
    if not runs:
        print("HARD FAIL: overlay needs --runs label:case.json:datadir")
        sys.exit(2)
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    colors = plt.cm.tab10(np.linspace(0.0, 0.9, len(runs)))
    for (label, cs, amp), col in zip(runs, colors):
        ex = extraction_summary(cs, amp, label=f" [{label}]")
        ax.semilogy(amp["tau"], np.abs(amp["a_vol"]) / cs["a0"], "-", lw=1.0,
                    color=col, label=rf"{label}: $|a_{{vol}}|/a_0$")
        ax.semilogy(cs["ref_tau"], cs["ref_amp"] / cs["a0"], "--", lw=1.0,
                    color=col, alpha=0.65, label=f"{label}: oracle")
    ax.set_xlabel(r"$\tau=\omega_0 t$")
    ax.set_ylabel(r"$|a|/a_0$")
    ax.set_title("Case 4: modal amplitude vs oracle across runs", fontsize=11)
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    ax.set_xlim(0.0, None)
    fig.tight_layout()
    out = Path(args.out) if args.out else default_out(runs[0][1], "overlay")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"FIGURES DONE: {out}")


# -------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="mode", required=True)

    p1 = sub.add_parser("cfield")
    p1.add_argument("--case", required=True)
    p1.add_argument("--data", required=True)
    p1.add_argument("--out", default=None)

    p2 = sub.add_parser("fit")
    p2.add_argument("--case", required=True)
    p2.add_argument("--data", required=True)
    p2.add_argument("--out", default=None)

    p3 = sub.add_parser("overlay")
    p3.add_argument("--runs", action="append", required=True,
                    help="label:case.json:datadir (repeatable)")
    p3.add_argument("--out", default=None)

    args = ap.parse_args()
    {"cfield": mode_cfield, "fit": mode_fit, "overlay": mode_overlay}[args.mode](args)


if __name__ == "__main__":
    main()
