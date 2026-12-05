#!/usr/bin/env python3
"""compare_YL v5 -- channelCHNS USA_ESTA vs Young-Laplace, two extraction surfaces.

Usage:
  python3 compare_YL_v5.py <run_dir> [case] [--nofig] [--pln T]
  python3 compare_YL_v5.py --selftest

<run_dir>   folder with run_info.txt, ycg.txt, diag_v_int.txt, pln_*.bin
<case>      54 or 90; overridden by th_s parsed from run_info.txt
--pln T     analyse only the plane nearest time T (default: t=0 and final)
--nofig     skip the PNG figures

New in v5 (vs v4):
* equimolar (mass) surface per row: r_eqm = (1/4) * sum_j (c_j - c_out) * dx,
  row background c_out = mean c over |x| > 0.4*LX. For a symmetric diffuse
  profile this is the equal-area dividing surface; the c=0 surface carries
  the O(Cn) level-set bias. Both surfaces are extracted and scored.
* radii measured as (x_right - x_left)/2 (offset-immune; awk cross-check).
* r0 = linear extrapolation of r(height) to the wall (v4's band-max within
  0.02 lambda inflated r0 by ~ cot(theta)*0.02 for the 54-deg overhang).
* h from a spherical-cap r^2 -> 0 apex fit (equimolar profile is cut off
  one interface width below the apex by req_min).
* member matched at the run's TRUE phase volume V_true = M_int_w(0)/sB^3
  (fallback V_ind(0)/sB^3 for old runs without the M_int_w column), plus
  members at V_ind(tE) and M_int_w(tE) -> extraction-convention spread is
  a measured number.
* banded profile residuals vs the V_true member: contact / lower / mid /
  apex, both surfaces (r0/contact-line is inside the validation criteria).
* grid, Bo, Cn, th_s auto-parsed from run_info.txt (new LX=3 runs and old
  LX=5 runs both handled; CLI overrides kept from v4).

Unit conventions: unchanged from v4 (REF in capillary-length units;
sB = Rad/sqrt(Bo) is the capillary length in code units; lengths measured
in code units are divided by sB for the lambda-unit tables).
Grid: wall-normal rows are Chebyshev-Lobatto, y_i = (LY/2)(1-cos(pi i/(NY-1)));
plane is row-major NY x NXP, x cell-centred x_j = -LX/2 + (j+0.5)*LX/NXP.
"""
import sys, os, glob, struct, math, re, bisect

REF = {
    54: dict(h=1.1580, r0=0.3072, rmax=0.5374, zc=0.5541, V=0.7451, Rh=0.511291,
             csv="spreading_phi54_V0p99Vstar.csv"),
    90: dict(h=1.4672, r0=0.9175, rmax=0.9175, zc=0.5792, V=2.8539, Rh=0.778842,
             csv="spreading_phi90_V0p99Vstar.csv"),
}
TOL_LEN, TOL_VOL = 0.075, 0.03


# ---- Young-Laplace equilibrium at a GIVEN volume (Cannon et al. AB2 port) ----
def yl_record(capLen, Rh, psi_cut, ds_scale=1.0, record=False):
    ds = min(1e-5 * abs(Rh), 1e-5 * abs(capLen), 1e-5) * ds_scale
    r = z = psi = dpsi = vol = cen = 0.0
    drP = dzP = dpsiP = 0.0
    pts = []
    for i in range(20_000_000):
        dr = ds * math.cos(psi); dz = ds * math.sin(psi)
        if i == 0: drP, dzP = dr, dz
        r += 1.5 * dr - 0.5 * drP; z += 1.5 * dz - 0.5 * dzP; drP, dzP = dr, dz
        sop = math.sin(psi) / r if r > 0 else 0.0
        dpsi = ds * (2.0 / Rh - z / (capLen * capLen) - sop)
        pp = psi; psi += 1.5 * dpsi - 0.5 * dpsiP
        vol += math.pi * r * r * dz; cen += z * math.pi * r * r * dz
        if record and i % 400 == 0: pts.append((r, z))
        if i > 0 and pp < psi_cut <= psi:
            if record: pts.append((r, z))
            return dict(h=z, r0=r, V=vol, zc=z - cen / vol,
                        rmax=max(p[0] for p in pts) if pts else r, pts=pts)
        if psi < 0.0 or psi > math.pi or \
           (z > 1e-3 and dpsi > 0.0 and dpsiP < 0.0): return None
        dpsiP = dpsi
    return None


_FOLD = {}


def fold_bracket(case):
    """Largest valid Rh of the psi_cut-terminated family (the critical Rh*),
    cached per case. Past Rh* the trajectory's psi_max falls below psi_cut and
    the record dies; V(Rh) rises steeply (dV/dRh -> inf) toward V* = V(Rh*),
    so the coarse scan must be refined by bisecting the validity boundary --
    a fixed 1% step overshoots the cliff entirely (54-deg: V jumps from
    0.7451 to V*=0.7526 within Rh* +/- 0.5%)."""
    if case in _FOLD: return _FOLD[case]
    psi_cut = math.pi - math.radians(case)
    hi = REF[case]["Rh"]
    while True:
        s = yl_record(1.0, hi * 1.01, psi_cut, ds_scale=5.0)
        if s is None or hi * 1.01 > 8.0 * REF[case]["Rh"]:
            break
        hi *= 1.01
    lo, hi2 = hi, hi * 1.01
    for _ in range(18):
        m = 0.5 * (lo + hi2)
        s = yl_record(1.0, m, psi_cut, ds_scale=2.0)
        if s is None: hi2 = m
        else: lo = m
    _FOLD[case] = lo
    return lo


def yl_member_at_volume(case, V_lam):
    """Lower-branch YL member whose volume is V_lam (lambda units). The
    bracket [0.05, fold] is monotone in V; targets above the fold volume
    return the fold (V*) member -- caller reports mem['V'] so this is
    visible."""
    psi_cut = math.pi - math.radians(case)
    hi = fold_bracket(case)
    # target at/above the attainable family limit? The th_s=90 family
    # terminates AT the REF member (psi_max -> psi_cut tangentially,
    # dV/dRh -> inf at the critical Rh): no bisection can resolve a target
    # within ~0.1% of that limit, so return the limiting member directly.
    m_hi = yl_record(1.0, hi, psi_cut, ds_scale=1.0)
    if m_hi is not None and V_lam >= 0.999 * m_hi["V"]:
        mem = yl_record(1.0, hi, psi_cut, ds_scale=1.0, record=True)
        if mem is not None: return mem
    lo = 0.05
    # staged bisection: coarse ds first (cheap), then finer ds. The AB2
    # startup kick makes the V error O(ds), so the root SHIFTS between ds
    # stages; each finer stage re-expands the bracket slightly so the finer
    # root stays inside. ds_scale=25 (v4) is silently wrong for the th_s=90
    # member (apex-region error amplification), so stages run at 5/2/1.
    for scale, n, expand in ((5.0, 12, 0.0), (2.0, 8, 0.02), (1.0, 8, 0.005)):
        if expand:
            lo, hi = lo * (1.0 - expand), hi * (1.0 + expand)
        for _ in range(n):
            m = 0.5 * (lo + hi)
            s = yl_record(1.0, m, psi_cut, ds_scale=scale)
            if s is None or s["V"] > V_lam: hi = m
            else: lo = m
    mem = yl_record(1.0, lo, psi_cut, ds_scale=1.0, record=True)
    if mem is None:
        mem = yl_record(1.0, 0.05, psi_cut, ds_scale=1.0, record=True)
    return mem
    if mem is None:
        mem = yl_record(1.0, 0.05, psi_cut, ds_scale=1.0, record=True)
    return mem


def member_interp(mem):
    """r(height above wall) in lambda units; mem pts are (r, z apex-down)."""
    mh = mem["h"]
    mpts = sorted(((r, mh - z) for r, z in mem["pts"]), key=lambda p: p[1])
    mhs = [p[1] for p in mpts]; mrs = [p[0] for p in mpts]
    def r_at(hL):
        if hL <= mhs[0]: return mrs[0]
        if hL >= mhs[-1]: return 0.0
        k = bisect.bisect_left(mhs, hL)
        t = (hL - mhs[k - 1]) / (mhs[k] - mhs[k - 1])
        return mrs[k - 1] + t * (mrs[k] - mrs[k - 1])
    return mh, r_at


# ---- input readers ----
def parse_run_info(path):
    txt = open(path).read()
    def f(pat, dflt):
        m = re.search(pat, txt)
        return float(m.group(1)) if m else dflt
    def i(pat, dflt):
        m = re.search(pat, txt)
        return int(m.group(1)) if m else dflt
    return dict(NY=i(r"NY=(\d+)", 129), NXP=i(r"NXP=(\d+)", 192),
                LX=f(r"LX=([\d.]+)", 5.0), LY=f(r"LY=([\d.]+)", 5.0),
                dt=f(r"dt=([\d.eE+-]+) ", 5e-4), t_tot=f(r"t_tot=([\d.]+)", 40.0),
                Cn=f(r"Cn=([\d.]+)", 0.05), Bo=f(r"Bo=([\d.]+)", 1.0),
                Rad=f(r"Rad=([\d.]+)", 1.0), th_s=f(r"th_s=([\d.]+)", 54.0))


def read_ycg(path):
    t, ycg, vol = [], [], []
    for ln in open(path):
        if ln.startswith("#") or not ln.strip(): continue
        a = ln.split()
        if len(a) >= 3:
            t.append(float(a[0])); ycg.append(float(a[1])); vol.append(float(a[2]))
    return t, ycg, vol


def read_diag(path):
    """Return (t, Ifrac, M_int_w, M_int_w_int); M_* are None if absent."""
    t, ifr, mw, mwi = [], [], [], []
    names = None
    for ln in open(path):
        if ln.startswith("#"):
            if "umax" in ln:
                names = ln.lstrip("#").split()
            continue
        if not ln.strip(): continue
        a = [float(x) for x in ln.split()]
        t.append(a[0])
        ifr.append(a[names.index("Ifrac")] if names and "Ifrac" in names else None)
        iw = names.index("M_int_w") if names and "M_int_w" in names else None
        ii = names.index("M_int_w_int") if names and "M_int_w_int" in names else None
        mw.append(a[iw] if iw is not None and len(a) > iw else None)
        mwi.append(a[ii] if ii is not None and len(a) > ii else None)
    return t, ifr, mw, mwi


def read_pln(path, NY, NXP):
    with open(path, "rb") as f:
        data = f.read()
    n = NY * NXP
    vals = struct.unpack("<%df" % n, data[:4 * n])
    return [vals[i * NXP:(i + 1) * NXP] for i in range(NY)]


# ---- plane geometry and two-surface extraction ----
def plane_order(pln, NY, LY):
    """Rows wall-outward and their height above the bubble's wall (code)."""
    y = [0.5 * LY * (1.0 - math.cos(math.pi * j / (NY - 1))) for j in range(NY)]
    jmax = max(range(NY), key=lambda j: max(pln[j]))
    if jmax < NY // 2:          # bubble on the bottom wall
        order = list(range(NY)); hgt = [y[j] for j in order]
    else:                        # bubble on the top wall
        order = list(range(NY - 1, -1, -1)); hgt = [LY - y[j] for j in order]
    return order, hgt


def extract(pln, order, NXP, LX, req_min, chord_min=0.0):
    """Per-row chord radius (c=0, both-sided) and equimolar radius, contiguous
    from the wall; terminated at the first invalid row. chord_min guards
    against a lifted axis cell above the apex producing a spurious micro-
    chord (one x centre sits at the axis when NXP is odd)."""
    dx = LX / NXP
    xs = [-0.5 * LX + (i + 0.5) * dx for i in range(NXP)]
    far = [i for i in range(NXP) if abs(xs[i]) > 0.4 * LX]
    chord, eqm = {}, {}
    for k, j in enumerate(order):
        row = pln[j]
        cout = sum(row[i] for i in far) / len(far)
        xl = xr = None
        for i in range(NXP - 1):
            c1, c2 = row[i], row[i + 1]
            if (c1 <= 0 < c2) or (c1 > 0 >= c2):
                w = c1 / (c1 - c2)
                x = xs[i] + w * dx
                if x < 0 and xl is None: xl = x
                if x >= 0 and xr is None: xr = x
            if xl is not None and xr is not None: break
        if xl is not None and xr is not None and xl < 0 <= xr:
            rc = 0.5 * (xr - xl)
            if rc > chord_min:
                chord[k] = rc
        reqm = 0.25 * sum((row[i] - cout) * dx for i in range(NXP))
        if reqm > req_min:
            eqm[k] = reqm
    for arr in (chord, eqm):
        seen = False
        for k in range(len(order)):
            if k not in arr: seen = True
            elif seen: del arr[k]
    return dx, chord, eqm


def _fit_extrapolate(hs, rs, nmax=8):
    """Least-squares line, returns intercept at h=0."""
    pts = list(zip(hs, rs))[:nmax]
    n = len(pts)
    if n == 0: return None
    if n == 1: return pts[0][1]
    sy = sum(p[0] for p in pts); sr = sum(p[1] for p in pts)
    syy = sum(p[0] * p[0] for p in pts); syr = sum(p[0] * p[1] for p in pts)
    den = n * syy - sy * sy
    if abs(den) < 1e-14: return sr / n
    slope = (n * syr - sy * sr) / den
    return (sr - slope * sy) / n


def _apex_fit(hs, rs, sB, nmax=12):
    """Apex height from linear fit of r^2 vs h over the top valid rows
    (locally spherical cap: r^2 ~ 2R(h_apex - h)). Only rows with
    r <= 0.4*rmax are used: the cap approximation holds only near the apex,
    and on coarse grids the top 12 rows span ~0.5 lambda of the overhanging
    54-deg shape, which biases the fit by ~+0.06 lambda."""
    if len(hs) < 4: return hs[-1] if hs else None
    rmax = max(rs)
    keep = [i for i in range(len(rs)) if rs[i] <= 0.4 * rmax]
    if len(keep) < 4: keep = list(range(len(rs)))[-4:]
    keep = keep[-nmax:]
    pts = [(hs[i], rs[i]) for i in keep]
    n = len(pts)
    sh = sum(p[0] for p in pts); sq = sum(p[1] * p[1] for p in pts)
    shh = sum(p[0] * p[0] for p in pts); shq = sum(p[0] * p[1] * p[1] for p in pts)
    den = n * shh - sh * sh
    if abs(den) < 1e-14: return hs[-1]
    beta = (n * shq - sh * sq) / den
    alpha = (sq - beta * sh) / n
    if beta >= -1e-12: return hs[-1]
    return min(max(-alpha / beta, hs[-1]), hs[-1] + 0.3 * sB)


def landmarks(hgt, chord, eqm, sB):
    """h via apex fit, r0 via wall extrapolation, rmax, volumes (code units)."""
    out = {}
    for tag, arr in (("c0", chord), ("eqm", eqm)):
        ks = sorted(arr)
        if not ks:
            out["h_" + tag] = out["r0_" + tag] = out["rmax_" + tag] = out["V_" + tag] = None
            continue
        hs = [hgt[k] for k in ks]; rs = [arr[k] for k in ks]
        out["h_" + tag] = _apex_fit(hs, rs, sB)
        band = [(hgt[k], arr[k]) for k in ks if hgt[k] < 0.05 * sB]
        out["r0_" + tag] = _fit_extrapolate(*zip(*band)) if band else rs[0]
        out["rmax_" + tag] = max(rs)
        dy = [0.0] * len(ks)
        for m in range(len(ks)):
            dy[m] = (hgt[ks[m + 1]] - hgt[ks[m - 1]]) / 2 if 0 < m < len(ks) - 1 else \
                    (hgt[ks[1]] - hgt[ks[0]]) if m == 0 and len(ks) > 1 else \
                    (hgt[ks[-1]] - hgt[ks[-2]]) if m == len(ks) - 1 and len(ks) > 1 else 0.0
        out["V_" + tag] = math.pi * sum(rs[m] ** 2 * dy[m] for m in range(len(ks)))
    return out


def band_residuals(hgt, arr, sB, mem):
    """Signed (r_sim - r_member) per height band, lambda units."""
    mh, r_at = member_interp(mem)
    bands = [("contact", 0.0, 0.1), ("lower", 0.1, 0.4),
             ("mid", 0.4, 0.75), ("apex", 0.75, 1.05)]
    res = {b[0]: [] for b in bands}
    for k, r in arr.items():
        hL = hgt[k] / sB
        if hL > 1.05 * mh: continue
        for name, a, b in bands:
            if a * mh <= hL < b * mh:
                res[name].append(r / sB - r_at(hL)); break
    out = {}
    for name in res:
        v = sorted(res[name])
        if not v: out[name] = (0, None, None); continue
        med = v[len(v) // 2]
        out[name] = (len(v), med, max(abs(x) for x in v))
    return out


# ---- reporting ----
def f4(x):
    return "None" if x is None else "%.4f" % x


def pf(d, tol=TOL_LEN):
    return "n/a" if d is None else ("PASS" if abs(d) < tol else "FAIL")


def analyse_plane(tag, pln, order, hgt, NXP, LX, sB, req_min, chord_min,
                  mem_true, ref, Mw_at=None):
    dx, chord, eqm = extract(pln, order, NXP, LX, req_min, chord_min)
    lm = landmarks(hgt, chord, eqm, sB)
    print("pln %s:" % tag)
    print("  c=0 : h=%s r0=%s rmax=%s  V=%s code^3"
          % (f4(lm["h_c0"]), f4(lm["r0_c0"]), f4(lm["rmax_c0"]), f4(lm["V_c0"])))
    print("  eqm : h=%s r0=%s rmax=%s  V=%s code^3%s"
          % (f4(lm["h_eqm"]), f4(lm["r0_eqm"]), f4(lm["rmax_eqm"]), f4(lm["V_eqm"]),
             "" if Mw_at is None else "  (vs M_int_w(t)=%s: %+.2f%%)"
             % (f4(Mw_at), 100 * (lm["V_eqm"] / Mw_at - 1))))
    print("  vs REF 0.99V* (lam):  h %s (%s)  r0 %s (%s)  rmax %s (%s)  [c0]"
          % ("%+.4f" % (lm["h_c0"] / sB - ref["h"]) if lm["h_c0"] is not None else "n/a",
             pf(lm["h_c0"] / sB - ref["h"]) if lm["h_c0"] is not None else "n/a",
             "%+.4f" % (lm["r0_c0"] / sB - ref["r0"]) if lm["r0_c0"] is not None else "n/a",
             pf(lm["r0_c0"] / sB - ref["r0"]) if lm["r0_c0"] is not None else "n/a",
             "%+.4f" % (lm["rmax_c0"] / sB - ref["rmax"]) if lm["rmax_c0"] is not None else "n/a",
             pf(lm["rmax_c0"] / sB - ref["rmax"]) if lm["rmax_c0"] is not None else "n/a"))
    if mem_true is not None:
        for tag2, key in (("c=0", "c0"), ("eqm", "eqm")):
            print("  vs member@V_true (%s): h %s  r0 %s (%+.1f%%)  rmax %s (lam)"
                  % (tag2,
                     "%+.4f" % (lm["h_" + key] / sB - mem_true["h"]) if lm["h_" + key] is not None else "n/a",
                     "%+.4f" % (lm["r0_" + key] / sB - mem_true["r0"]) if lm["r0_" + key] is not None else "n/a",
                     100 * (lm["r0_" + key] / sB / mem_true["r0"] - 1) if lm["r0_" + key] is not None else 0,
                     "%+.4f" % (lm["rmax_" + key] / sB - mem_true["rmax"]) if lm["rmax_" + key] is not None else "n/a"))
        for tag2, arr in (("c=0", chord), ("eqm", eqm)):
            br = band_residuals(hgt, arr, sB, mem_true)
            txt = "  bands %s vs member (signed med / max, lam): " % tag2
            print(txt + "  ".join("%s[n=%d] %s/%s" % (b, v[0],
                  "None" if v[1] is None else "%+.4f" % v[1],
                  "None" if v[2] is None else "%.4f" % v[2]) for b, v in br.items()))
    return lm, chord, eqm, dx


# ---- figures ----
def figures(rundir, case, ref, sB, pln, order, hgt, xs, chord, eqm, mem_true,
            csv_curve, t, ycg, vol, mw):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib missing; figures skipped)")
        return
    # profile overlay (lambda units)
    fig, ax = plt.subplots(figsize=(6, 5.4))
    for arr, lab, st in ((chord, "c=0 chord", "o-"), (eqm, "equimolar", "s-")):
        ks = sorted(arr)
        ax.plot([arr[k] / sB for k in ks], [hgt[k] / sB for k in ks], st,
                ms=3, lw=1.0, label="channelCHNS %s" % lab)
    if mem_true is not None:
        mh, r_at = member_interp(mem_true)
        hh = [mem_true["h"] * x / 200.0 for x in range(201)]
        ax.plot([r_at(h) for h in hh], hh, "-", color="C2", lw=1.8,
                label="YL member at V_true")
    if csv_curve:
        ax.plot([p[0] for p in csv_curve], [p[1] for p in csv_curve], "--",
                color="C3", lw=1.5, label="YL 0.99V* (design)")
    ax.axhline(0, color="k", lw=1.0)
    ax.set_xlabel("radius r / lambda"); ax.set_ylabel("height above wall / lambda")
    ax.set_aspect("equal")
    ax.set_xlim(0, 1.15 * ref["rmax"] * 1.5)
    ax.set_ylim(-0.32, 1.6 * ref["h"])
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 1.01), framealpha=0.9)
    fig.savefig(os.path.join(rundir, "compare_YL_v5_profile.png"),
                dpi=150, bbox_inches="tight"); plt.close(fig)
    # field
    fig, ax = plt.subplots(figsize=(6, 5))
    H = [[hgt[k] for k in range(len(order))] for _ in range(1)]  # noqa
    C = [pln[j] for j in order]
    pc = ax.pcolormesh(xs, [hgt[k] for k in range(len(order))], C,
                       shading="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(pc, ax=ax, label="phase field $c$")
    ax.contour(xs, [hgt[k] for k in range(len(order))], C, levels=[0.0],
               colors="k", linewidths=1.2)
    if mem_true is not None:
        mh, r_at = member_interp(mem_true)
        hh = [mem_true["h"] * x / 200.0 for x in range(201)]
        ax.plot([r_at(h) * sB for h in hh], [h * sB for h in hh], "-", color="w", lw=1.5)
        ax.plot([-r_at(h) * sB for h in hh], [h * sB for h in hh], "-", color="w", lw=1.5)
    ax.set_xlabel("x (code units)"); ax.set_ylabel("height above wall (code units)")
    ax.set_aspect("equal")
    fig.savefig(os.path.join(rundir, "compare_YL_v5_field.png"),
                dpi=150, bbox_inches="tight"); plt.close(fig)
    # time series
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
    a1.plot(t, ycg, "-", label="$y_{cg}$ (c$\\geq$0)")
    if mem_true is not None:
        a1.axhline(mem_true["zc"] * sB, color="k", ls="--",
                   label="member zc=%.4f code" % (mem_true["zc"] * sB))
    a1.axhline(ref["zc"] * sB, color="k", ls=":", alpha=0.4,
               label="0.99V* zc=%.4f" % (ref["zc"] * sB))
    a1.set_ylabel("$y_{cg}$"); a1.legend(loc="best", fontsize=8)
    a2.plot(t, vol, "-", color="tab:blue", label="$V_{ind}$")
    if mw and mw[0] is not None:
        # BUGFIX 2026-12-06: plot M_int_w against its own diag times when the diag and
        # ycg row counts differ (dt_rms != dt_mp); plotting mw against ycg t misaligned.
        if len(mw) == len(t):
            a2.plot(t, [m for m in mw], "-", color="tab:orange", label="$M_{int\\_w}$")
        else:
            a2.plot(td, [m for m in mw], "-", color="tab:orange", label="$M_{int\\_w}$")
    a2.axhline(ref["V"] * sB ** 3, color="k", ls="--", label="0.99V* V")
    a2.set_xlabel("t"); a2.set_ylabel("volume (code$^3$)"); a2.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(rundir, "compare_YL_v5_timeseries.png"),
                dpi=150, bbox_inches="tight"); plt.close(fig)
    print("  wrote compare_YL_v5_{profile,field,timeseries}.png")


# ---- selftest ----
def selftest():
    ok = True
    for case in (54, 90):
        ref = REF[case]
        mem = yl_member_at_volume(case, ref["V"])
        d = {k: mem[k] - ref[k] for k in ("h", "r0", "rmax", "zc", "V")}
        print("selftest member th_s=%d: h=%+.5f r0=%+.5f rmax=%+.5f zc=%+.5f V=%+.5f (lam)"
              % (case, d["h"], d["r0"], d["rmax"], d["zc"], d["V"]))
        bad = max(abs(v) for v in d.values())
        print("  member solver vs REF: %s (worst %.2e)" % ("PASS" if bad < 2e-3 else "FAIL", bad))
        ok &= bad < 2e-3

    # campaign-realistic sub-fold targets (54: V_true and V_ind(tE) of the
    # cn25 run; 90: a mid-family volume on the steep part of the curve)
    for case, Vt in ((54, 0.7472), (54, 0.667), (90, 2.0)):
        mem = yl_member_at_volume(case, Vt)
        dv = (mem["V"] - Vt) / Vt
        print("selftest member th_s=%d at V=%.4f: got V=%.4f (%+.3f%%) h=%.4f"
              % (case, Vt, mem["V"], 100 * dv, mem["h"]))
        good = abs(dv) < 3e-3
        print("  volume match: %s" % ("PASS" if good else "FAIL"))
        ok &= good

    # synthetic plane: member at 0.99V* rendered as tanh, w=0.11 code, on the
    # cn25 grid; bulk lifted by +0.016 to exercise the background subtraction.
    case = 54; ref = REF[case]
    NY, NXP, LX, LY = 257, 231, 3.0, 5.0
    Rad, Bo = 1.0, 0.5021
    sB = Rad / math.sqrt(Bo)
    mem = yl_member_at_volume(case, ref["V"])
    mh, r_at = member_interp(mem)
    w, lift = 0.11, 0.016
    dx = LX / NXP
    xs = [-0.5 * LX + (i + 0.5) * dx for i in range(NXP)]
    pln = []
    for j in range(NY):
        y = 0.5 * LY * (1.0 - math.cos(math.pi * j / (NY - 1)))
        hL = y / sB
        r = r_at(hL) * sB if hL < mh else 0.0
        pln.append([lift + math.tanh((r - abs(x)) / w) for x in xs])
    order, hgt = plane_order(pln, NY, LY)
    req_min = 0.12
    chord_min = max(0.02 * sB, 2.0 * LX / NXP)
    _, chord, eqm = extract(pln, order, NXP, LX, req_min, chord_min)
    lm = landmarks(hgt, chord, eqm, sB)
    errs = {
        "h_c0": abs(lm["h_c0"] / sB - mem["h"]),
        "h_eqm": abs(lm["h_eqm"] / sB - mem["h"]),
        "r0_c0": abs(lm["r0_c0"] / sB - mem["r0"]),
        "r0_eqm": abs(lm["r0_eqm"] / sB - mem["r0"]),
        "rmax_c0": abs(lm["rmax_c0"] / sB - mem["rmax"]),
        "rmax_eqm": abs(lm["rmax_eqm"] / sB - mem["rmax"]),
    }
    print("synthetic extraction (tanh w=%.2f code, lift +%.3f, cn25 grid):" % (w, lift))
    for k, v in errs.items():
        print("  %-8s err %.4f lam" % (k, v))
    verr = abs(lm["V_eqm"] / sB ** 3 - mem["V"])
    print("  V_eqm   err %.4f lam^3 (%.2f%%)" % (verr, 100 * verr / mem["V"]))
    worst = max(errs.values())
    print("  extraction recovery: %s (worst landmark err %.4f lam)"
          % ("PASS" if worst < 0.02 else "FAIL", worst))
    ok &= worst < 0.02 and verr < 0.015 * mem["V"]
    print("SELFTEST %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


# ---- main ----
def main():
    args = sys.argv[1:]
    if args and args[0] == "--selftest":
        return selftest()
    rundir = args[0]
    case_arg = int(args[1]) if len(args) > 1 and args[1].isdigit() else 54
    nofig = "--nofig" in args
    pln_sel = None
    if "--pln" in args: pln_sel = float(args[args.index("--pln") + 1])

    ri = parse_run_info(os.path.join(rundir, "run_info.txt"))
    NY, NXP, LX, LY = ri["NY"], ri["NXP"], ri["LX"], ri["LY"]
    Bo, Rad, Cn = ri["Bo"], ri["Rad"], ri["Cn"]
    case = int(round(ri["th_s"]))
    if case != case_arg:
        print("NOTE: run_info th_s=%d overrides argv case=%d" % (case, case_arg))
    sB = Rad / math.sqrt(Bo)
    ref = REF[case]
    print("=== %s  (th_s=%d Bo=%g Rad=%g Cn=%g dt=%g t_tot=%g; NY=%d NXP=%d LX=%g LY=%g)"
          % (os.path.basename(rundir.rstrip("/")), case, Bo, Rad, Cn, ri["dt"],
             ri["t_tot"], NY, NXP, LX, LY))
    print("    sB = Rad/sqrt(Bo) = %.5f code" % sB)

    # time series
    t, ycg, vol = read_ycg(os.path.join(rundir, "ycg.txt"))
    n20 = max(1, len(t) // 5)
    ycgE = sum(ycg[-n20:]) / n20
    VindE = sum(vol[-n20:]) / n20
    dtot = (vol[-1] - vol[0]) / vol[0]
    print("ycg: %d rows t=[%.2g..%.2g]  last-20%%: y_cg=%.4f code  V_ind=%.4f code^3 (%.4f lam^3)"
          % (len(t), t[0], t[-1], ycgE, VindE, VindE / sB ** 3))
    print("    V_ind drift since t=0: %+.2f%%  %s"
          % (100 * dtot, "(volume budget FAIL)" if abs(dtot) > TOL_VOL else "(ok)"))

    td, ifr, mw, mwi = read_diag(os.path.join(rundir, "diag_v_int.txt"))
    if mw and mw[0] is not None:
        V_true = mw[0] / sB ** 3
        # last-20% mean over the DIAG array's own tail. BUGFIX 2026-12-06: this used
        # to be mw[min(n20, len(mw)-1)] with n20 = len(ycg rows)//5, i.e. a YCG row
        # count used as a DIAG index -> it read the row at t ~ 0.2*t_tot, not tE
        # (cn25 printed 2.1373 = M_int_w(t=8.0); t300 printed 2.3767 = M(60.7)).
        n20d = max(1, len(mw) // 5)
        tail = [m for m in mw[-n20d:] if m is not None]
        MwE = (sum(tail) / len(tail)) if tail else None
        MwEnd = next((m for m in reversed(mw) if m is not None), None)
        if MwE is not None:
            print("diag: M_int_w(0)=%.4f code^3 -> V_true=%.4f lam^3; M_int_w(last-20%% mean)=%.4f (%.4f lam^3, %+.2f%%)  M_int_w(t_end)=%.4f"
                  % (mw[0], V_true, MwE, MwE / sB ** 3, 100 * (MwE / mw[0] - 1), MwEnd))
    else:
        V_true = vol[0] / sB ** 3
        MwE = None
        print("diag: no M_int_w column (old run) -> V_true fallback = V_ind(0) = %.4f lam^3" % V_true)

    # members
    mem_true = yl_member_at_volume(case, V_true)
    fold_note = "  (target above fold; using V* member)" if mem_true["V"] < 0.999 * V_true else ""
    mem_Vind = yl_member_at_volume(case, VindE / sB ** 3)
    mem_Mw = yl_member_at_volume(case, MwE / sB ** 3) if MwE else None
    print("YL members (lam):            h        r0       rmax      zc       V")
    print("  V_true=%.4f%s  %.4f  %.4f  %.4f  %.4f  %.4f"
          % (V_true, " " * max(0, 18 - len("%.4f" % V_true)) if False else " " * 6,
             mem_true["h"], mem_true["r0"], mem_true["rmax"], mem_true["zc"], mem_true["V"]) + fold_note)
    print("  V_ind(tE)=%.4f       %.4f  %.4f  %.4f  %.4f  %.4f"
          % (VindE / sB ** 3, mem_Vind["h"], mem_Vind["r0"], mem_Vind["rmax"],
             mem_Vind["zc"], mem_Vind["V"]))
    if mem_Mw is not None:
        print("  M_int_w(E20)=%.4f       %.4f  %.4f  %.4f  %.4f  %.4f"
              % (MwE / sB ** 3, mem_Mw["h"], mem_Mw["r0"], mem_Mw["rmax"],
                 mem_Mw["zc"], mem_Mw["V"]))
    print("  REF 0.99V*:           %.4f  %.4f  %.4f  %.4f  %.4f"
          % (ref["h"], ref["r0"], ref["rmax"], ref["zc"], ref["V"]))

    # planes
    plns = sorted(glob.glob(os.path.join(rundir, "pln_*.bin")),
                  key=lambda p: float(os.path.basename(p)[4:-4]))
    if not plns:
        print("no pln_*.bin in %s (time-series-only run)" % rundir)
        return 0
    req_min = max(0.03, 1.5 * Cn * sB)
    chord_min = max(0.02 * sB, 2.0 * LX / NXP)
    print("req_min (eqm) = %.3f, chord_min = %.3f code" % (req_min, chord_min))
    picks = [plns[0], plns[-1]] if pln_sel is None else \
            [min(plns, key=lambda p: abs(float(os.path.basename(p)[4:-4]) - pln_sel))]
    Mw_of = {}
    for p in picks:
        tp = float(os.path.basename(p)[4:-4])
        k = min(range(len(td)), key=lambda i: abs(td[i] - tp)) if td else None
        Mw_of[p] = mw[k] if (k is not None and mw and mw[k] is not None) else None
    last = None
    for p in picks:
        tp = os.path.basename(p)[4:-4]
        pln = read_pln(p, NY, NXP)
        order, hgt = plane_order(pln, NY, LY)
        last = analyse_plane(tp, pln, order, hgt, NXP, LX, sB, req_min,
                             chord_min, mem_true, ref, Mw_of[p])
    # csv reference curve
    csvf = os.path.join(os.path.dirname(os.path.abspath(__file__)), ref["csv"])
    csv_curve = None
    if os.path.exists(csvf):
        rp = []
        for ln in open(csvf):
            if ln.startswith("#") or not ln.strip(): continue
            a = ln.split(); rp.append((float(a[0]), float(a[1])))
        href = max(z for _, z in rp)
        csv_curve = [(r, href - z) for r, z in rp]
    if not nofig and last is not None:
        lm, chord, eqm, dx = last
        xs = [-0.5 * LX + (i + 0.5) * dx for i in range(NXP)]
        figures(rundir, case, ref, sB, pln, order, hgt, xs, chord, eqm,
                mem_true, csv_curve, t, ycg, vol, mw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
