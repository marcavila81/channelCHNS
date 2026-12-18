#!/usr/bin/env python3
"""Initial-condition generator for channelCHNS restart runs (-Drestart=1):
build ch_s.bin / ux_s.bin / uy_s.bin / uz_s.bin (spectral, float32) plus
per-case diagnostics.

Modes:
  --mode yl      (default, case 2): axisymmetric Young-Laplace member at a
                 target volume, plus case2_yl_profile.txt / case2_ygrid.txt.
  --mode capwave (case 4): capillary-wave slab,
                 c = tanh((y - y0 - a*cos(2*pi*x/LX)) / (sqrt(2)*Cn)),
                 z-invariant, light phase (c=+1) above by default
                 (RT-stable orientation for rho_r < 1), release from rest
                 (zero velocity files), plus case4_capwave_ic.txt.

Layout (mirrors the code exactly):
  - physical padded real grid per row i: A[ix, l], ix in [0,NXP), l in [0,2*NZP-2),
    x = LX*(ix/NXP - 0.5), z = LZ*(l/(2*NZP-2) - 0.5),
    y_i = LY/2*(2*(1-p_y)*(0.5-0.5*cos(pi*i/(NY-1))) + 2*p_y*i/(NY-1))
    with p_y from --p_y (default 0 = Chebyshev, same as add_drop_k; mirrors
    mod_compFD.cu; honored by BOTH modes via y_nodes() since the p_y extension).
  - fftForward = cuFFT R2C rank-2 over dims {NXP, 2*NZP-2}: only the LAST (z)
    dimension is R2C-halved; the x dimension gets a full complex FFT. numpy:
    F = rfft(fft(A, axis=1), axis=2), then normalize by 1/(NXP*(2*NZP-2)).
    (Verified empirically against ch0.bin of a 1-step run: max abs err 1.3e-4
    = float32 storage rounding.)
  - padBackward packs ch[h], h = i*NX*NZ + mx*NZ + mz, from pad[hp],
    hp = i*NXP*NZP + ip*NZP + kp, ip = mx (mx<NX/2) else NXP+(mx-NX),
    kp = mz; ch entries with mx==NX/2 or mz==NZ-1 are zeroed.
  - ch_s.bin = NY*NX*NZ float2, little-endian, (real, imag) interleaved.

Signed distance to the YL surface uses the local-normal approximation
d = (r - r_s(y)) * cos(alpha(y)) with alpha the member interface slope; the
O(slope^2) remainder is relaxed by the stationarity run.

YL member machinery is imported from p2c_meter/compare_YL_v5.py.
"""
import argparse, hashlib, json, math, os, struct, sys

import numpy as np
# numpy 2.x removed np.trapz (renamed np.trapezoid); restore the alias (same
# shim as analysis.py).
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

HERE = os.path.dirname(os.path.abspath(__file__))

_YL = None


def yl():
    """Lazy import of p2c_meter/compare_YL_v5 (only needed for --mode yl)."""
    global _YL
    if _YL is None:
        sys.path.insert(0, os.path.join(HERE, "..", "p2c_meter"))
        import compare_YL_v5
        _YL = compare_YL_v5
    return _YL


def yl_member_code(case_deg, V_lam, sB):
    """Member at volume V_lam (lambda^3); returns (mh_code, r_at_code, mem)."""
    mem = yl().yl_member_at_volume(case_deg, V_lam)
    mh_lam, r_at_lam = yl().member_interp(mem)
    def r_at_code(h_code):
        return r_at_lam(h_code / sB) * sB
    return mh_lam * sB, r_at_code, mem


def pinned_scaled_member(case_deg, V_lam, sB, r0_code, s):
    """Member scaled by s about the wall contact point, contact line PINNED at
    r0: h' = s*h, r'(h') = max(r0 + s*(r_s(h'/s) - r0), 0) (negative-r remnant
    clamped to the axis). Returns (mh_code, r_at, V_code)."""
    mh, r_at, mem = yl_member_code(case_deg, V_lam, sB)
    mh2 = s * mh
    def r_at2(h_code):
        if h_code >= mh2: return 0.0
        return max(r0_code + s * (r_at(h_code / s) - r0_code), 0.0)
    # volume of the scaled profile: V = int pi r'^2 dh'
    hs = np.linspace(0.0, mh2, 20001)
    rs = np.array([r_at2(h) for h in hs])
    V = float(np.trapz(math.pi * rs**2, hs))
    return mh2, r_at2, V


def solve_pinned_s(case_deg, V_lam, sB, r0_code, V_target):
    """Bisection for s with V_pinned(s) = V_target (code^3)."""
    lo, hi = 0.5, 4.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        _, _, V = pinned_scaled_member(case_deg, V_lam, sB, r0_code, mid)
        if V < V_target: lo = mid
        else: hi = mid
    s = 0.5 * (lo + hi)
    _, _, V = pinned_scaled_member(case_deg, V_lam, sB, r0_code, s)
    return s, V


def y_nodes(NY, LY, p_y):
    """Wall-normal node set: the p_y blend from mod_compFD.cu.
    y_i = (LY/2)*[2*(1-p_y)*(0.5-0.5*cos(pi*i/(NY-1))) + 2*p_y*i/(NY-1)]
    p_y=0 -> Chebyshev, p_y=1 -> uniform. At p_y=0 this is bit-identical to
    the historical hardcoded 0.5*LY*(1-cos(pi*i/(NY-1))) (power-of-2 scaling
    commutes with rounding; the +2*p_y*i/(NY-1) term is exactly +0.0)."""
    return np.array([0.5 * LY * (2.0 * (1.0 - p_y) * (0.5 - 0.5 * math.cos(math.pi * i / (NY - 1)))
                                   + 2.0 * p_y * i / (NY - 1))
                     for i in range(NY)])


def gen(NY, NX, NZ, LX, LY, LZ, Cn, case_deg, Bo, Rad, V_lam_target, outdir,
        pin_r0=None, V_code_target=None, p_y=0.0):
    NXP = NX + NX // 2
    NZP = NZ + NZ // 2
    sB = Rad / math.sqrt(Bo)          # lambda in code units
    mh_code, r_at, mem = yl_member_code(case_deg, V_lam_target, sB)
    V_code = mem["V"] * sB**3
    r0_code = mem["r0"] * sB
    if pin_r0 is not None:
        # pinned-contact-line scaled member hitting V_code_target
        s, V_code = solve_pinned_s(case_deg, V_lam_target, sB, r0_code, V_code_target)
        mh_code, r_at, _ = pinned_scaled_member(case_deg, V_lam_target, sB, r0_code, s)
        print(f"pinned scale: s={s:.6f} (pin r0={r0_code:.6f}) -> V={V_code:.6f} code^3 "
              f"(target {V_code_target:.4f}); h={mh_code:.4f} code")
    else:
        print(f"member: V={mem['V']:.6f} lam^3 = {V_code:.6f} code^3 (target {V_lam_target:.4f} lam^3); "
              f"h={mem['h']*sB:.4f} r0={mem['r0']*sB:.4f} code")

    # grids: wall-normal nodes honor --p_y (blend from mod_compFD.cu, shared with
    # capwave via y_nodes); member/profile evaluation unchanged, only the
    # sampling nodes change. At p_y=0 bit-identical to the old hardcoded line.
    y = y_nodes(NY, LY, p_y)
    ix = np.arange(NXP); x = LX * (ix / NXP - 0.5)
    l = np.arange(2 * NZP - 2); z = LZ * (l / (2 * NZP - 2) - 0.5)
    X, Z = np.meshgrid(x, z, indexing="ij")      # (NXP, 2NZP-2)
    R = np.hypot(X, Z)

    # physical c per y-row; liquid (drop) is c=+1 INSIDE, i.e. r < r_s(y)
    A = np.empty((NY, NXP, 2 * NZP - 2), dtype=np.float64)
    for i, yi in enumerate(y):
        rs = r_at(yi) if yi < mh_code else 0.0     # member radius at this height (code)
        eps = 1e-4 * mh_code
        if 0 < yi < mh_code:
            slope = (r_at(yi + eps) - r_at(yi - eps)) / (2 * eps)
            alpha = math.atan(slope)
        else:
            alpha = 0.0
        if yi < mh_code:
            d = (rs - R) * math.cos(alpha)         # signed distance, positive inside
        else:
            d = (mh_code - yi) - R                 # above the apex: distance to the apex cap, gas elsewhere
        A[i] = np.tanh(d / (math.sqrt(2.0) * Cn))

    # forward FFT: full complex FFT over x (NXP), R2C over the last (z) dim
    # -> (NY, NXP, NZP); cuFFT plan n={NXP, 2*NZP-2} R2C, then their normalize
    # by 1/(NXP*(2*NZP-2)). numpy forward transforms are unnormalized.
    F = np.fft.rfft(np.fft.fft(A, axis=1), axis=2)  # (NY, NXP, NZP), unnormalized
    F /= (NXP * (2 * NZP - 2))
    ch = np.zeros((NY, NX, NZ), dtype=np.complex128)
    for mx in range(NX):
        ip = mx if mx < NX // 2 else NXP + (mx - NX)
        for mz in range(NZ):
            if mx == NX // 2 or mz == NZ - 1:
                continue                           # zeroed by padBackward_k
            ch[:, mx, mz] = F[:, ip, mz]
    chf = ch.reshape(-1)
    buf = np.empty(2 * chf.size, dtype=np.float32)
    buf[0::2] = chf.real.astype(np.float32)
    buf[1::2] = chf.imag.astype(np.float32)

    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "ch_s.bin"), "wb") as f:
        f.write(buf.tobytes())
    zero = np.zeros(2 * NY * NX * NZ, dtype=np.float32)
    for nm in ("ux_s.bin", "uy_s.bin", "uz_s.bin"):
        with open(os.path.join(outdir, nm), "wb") as f:
            f.write(zero.tobytes())

    # profile polyline (r, height above wall) in code units
    with open(os.path.join(outdir, "case2_yl_profile.txt"), "w") as f:
        if pin_r0 is not None:
            f.write("# r height_above_wall (code units); pinned-contact-line scaled member, "
                    "s=%.8f, V=%.6f code^3\n" % (s, V_code))
            for h in np.linspace(0, mh_code, 400):
                f.write("%.10f %.10f\n" % (r_at(h), h))
        else:
            mh_lam, r_at_lam = yl().member_interp(mem)
            f.write("# r height_above_wall (code units); YL member at V=%.6f lam^3\n" % mem["V"])
            for hL in np.linspace(0, mh_lam, 400):
                f.write("%.10f %.10f\n" % (r_at_lam(hL) * sB, hL * sB))
    with open(os.path.join(outdir, "case2_ygrid.txt"), "w") as f:
        f.write("# y nodes, LY/2*(2*(1-p_y)*(0.5-0.5*cos(pi*i/(NY-1))) + 2*p_y*i/(NY-1)), p_y=%.10g\n" % p_y)
        for i in range(NY):
            f.write("%.10f\n" % y[i])

    sha = hashlib.sha256(open(os.path.join(outdir, "ch_s.bin"), "rb").read()).hexdigest()
    print(f"wrote {outdir}/ch_s.bin ux_s.bin uy_s.bin uz_s.bin case2_yl_profile.txt case2_ygrid.txt")
    print(f"sha256(ch_s.bin) = {sha}")
    info = {"sha256_ch_s": sha, "V_code": V_code, "sB": sB, "member_V_lam": mem["V"],
            "h_code": mh_code, "r0_code": r0_code, "p_y": p_y}
    if pin_r0 is not None:
        info["pin_r0"] = pin_r0
        info["scale_s"] = s
        info["V_code_target"] = V_code_target
    return info


def gen_capwave(NY, NX, NZ, LX, LY, LZ, Cn, a, y0, light, outdir, p_y=0.0):
    """Case-4 capillary-wave slab IC: c = tanh((y - y0 - a*cos(2*pi*x/LX))
    / (sqrt(2)*Cn)), z-invariant; light phase (c=+1) above by default.
    Release from rest: ch_s.bin + zero ux/uy/uz_s.bin + diagnostics."""
    if not 0.0 < y0 < LY:
        raise SystemExit("y0 must lie inside the channel (0 < y0 < LY)")
    if a < 0.0:
        raise SystemExit("a must be >= 0")
    NXP = NX + NX // 2
    NZP = NZ + NZ // 2
    k = 2.0 * math.pi / LX
    w = math.sqrt(2.0) * Cn

    # grids: identical conventions to gen() (mirror the code exactly);
    # wall-normal nodes: the p_y blend from mod_compFD.cu, shared via y_nodes()
    y = y_nodes(NY, LY, p_y)
    ix = np.arange(NXP)
    x = LX * (ix / NXP - 0.5)
    eta = y0 + a * np.cos(k * x)                    # interface height (NXP,)

    A = np.empty((NY, NXP, 2 * NZP - 2), dtype=np.float64)
    for i, yi in enumerate(y):
        c1d = np.tanh((yi - eta) / w)               # +1 above (light above)
        if light == "below":
            c1d = -c1d
        A[i, :, :] = c1d[:, np.newaxis]             # z-invariant slab (broadcast over z)

    # forward FFT + packing: identical to gen() (verified against ch0.bin
    # of a 1-step run in the case-2 work, max abs err 1.3e-4 = float32).
    # CONTRACT: this numpy emulation of the cuFFT R2C rank-2 plan is exact
    # only because the profile is EVEN in x (cos(kx)): the x-DFT of every
    # z-column is purely real, so the ComplexWarning from rfft discarding
    # the x-FFT's imaginary part is benign (discarded values ~1e-17).  For
    # an x-ASYMMETRIC IC use fft twice + truncate: F = fft(fft(A,1),2)[:,:,:NZP].
    F = np.fft.rfft(np.fft.fft(A, axis=1), axis=2)  # (NY, NXP, NZP), unnormalized
    F /= (NXP * (2 * NZP - 2))
    ch = np.zeros((NY, NX, NZ), dtype=np.complex128)
    for mx in range(NX):
        ip = mx if mx < NX // 2 else NXP + (mx - NX)
        for mz in range(NZ):
            if mx == NX // 2 or mz == NZ - 1:
                continue                           # zeroed by padBackward_k
            ch[:, mx, mz] = F[:, ip, mz]
    chf = ch.reshape(-1)
    buf = np.empty(2 * chf.size, dtype=np.float32)
    buf[0::2] = chf.real.astype(np.float32)
    buf[1::2] = chf.imag.astype(np.float32)

    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "ch_s.bin"), "wb") as f:
        f.write(buf.tobytes())
    zero = np.zeros(2 * NY * NX * NZ, dtype=np.float32)
    for nm in ("ux_s.bin", "uy_s.bin", "uz_s.bin"):
        with open(os.path.join(outdir, nm), "wb") as f:
            f.write(zero.tobytes())

    # diagnostics: analytic c(y) at the crest (x=0) and trough (x=-LX/2)
    with open(os.path.join(outdir, "case4_capwave_ic.txt"), "w") as f:
        f.write("# case-4 capwave IC diagnostics: y, c(y, x=0), c(y, x=-LX/2)\n")
        f.write("# a=%.10g y0=%.10g k=%.10g light=%s Cn=%g p_y=%g "
                "(tanh((y - y0 - a*cos(kx))/(sqrt(2)*Cn)))\n"
                % (a, y0, k, light, Cn, p_y))
        for yi in y:
            c_crest = math.tanh((yi - y0 - a) / w)
            c_trough = math.tanh((yi - y0 + a) / w)
            if light == "below":
                c_crest, c_trough = -c_crest, -c_trough
            f.write("%.10f %.10f %.10f\n" % (yi, c_crest, c_trough))

    sha = hashlib.sha256(open(os.path.join(outdir, "ch_s.bin"), "rb").read()).hexdigest()
    print(f"wrote {outdir}/ch_s.bin ux_s.bin uy_s.bin uz_s.bin case4_capwave_ic.txt")
    print(f"sha256(ch_s.bin) = {sha}")
    return {"sha256_ch_s": sha, "mode": "capwave", "a": a, "y0": y0, "k": k,
            "light": light, "Cn": Cn, "LX": LX, "LY": LY, "LZ": LZ,
            "NY": NY, "NX": NX, "NZ": NZ, "p_y": p_y}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--NY", type=int, required=True)
    ap.add_argument("--NX", type=int, required=True)
    ap.add_argument("--NZ", type=int, required=True)
    ap.add_argument("--LX", type=float, required=True)
    ap.add_argument("--LY", type=float, required=True)
    ap.add_argument("--LZ", type=float, required=True)
    ap.add_argument("--Cn", type=float, required=True)
    ap.add_argument("--th_s", type=float, default=54.0)
    ap.add_argument("--Bo", type=float, default=0.5021)
    ap.add_argument("--Rad", type=float, default=1.0)
    ap.add_argument("--V_lam", type=float, default=0.7520, help="target member volume in lambda^3")
    ap.add_argument("--pin_r0", type=float, default=None,
                    help="pin the contact line at this r0 (code units) and scale the member "
                         "about the contact point by s, solved so V = --V_code_target")
    ap.add_argument("--V_code", type=float, default=None,
                    help="target IC volume in code^3 for --pin_r0 mode")
    ap.add_argument("--mode", choices=["yl", "capwave"], default="yl")
    ap.add_argument("--a", type=float, default=None,
                    help="capwave: interface amplitude a (code units), required")
    ap.add_argument("--y0", type=float, default=None,
                    help="capwave: mean interface height (default LY/2, mid-channel)")
    ap.add_argument("--light", choices=["above", "below"], default="above",
                    help="capwave: side holding the light phase c=+1 "
                         "(default above = RT-stable for rho_r < 1)")
    ap.add_argument("--p_y", type=float, default=0.0,
                    help="wall-normal grid blend: 0=Chebyshev (default, production), "
                         "1=uniform; honored by BOTH modes; must match the solver's "
                         "-Dp_y build flag")
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    if a.mode == "capwave":
        if a.a is None:
            ap.error("--a is required for --mode capwave")
        y0 = a.y0 if a.y0 is not None else 0.5 * a.LY
        info = gen_capwave(a.NY, a.NX, a.NZ, a.LX, a.LY, a.LZ, a.Cn,
                           a.a, y0, a.light, a.outdir, p_y=a.p_y)
    else:
        info = gen(a.NY, a.NX, a.NZ, a.LX, a.LY, a.LZ, a.Cn, a.th_s, a.Bo, a.Rad,
                   a.V_lam, a.outdir,
                   pin_r0=a.pin_r0, V_code_target=a.V_code, p_y=a.p_y)
    with open(os.path.join(a.outdir, "ic_info.json"), "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
