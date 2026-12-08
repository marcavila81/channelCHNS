#!/usr/bin/env python3
"""test_capwave_ic.py -- validate a case-4 capillary-wave IC against the
analytic slab profile.  Pure standard library (no numpy): runs anywhere,
including on cluster head nodes.

Validates (independently of how ch_s.bin was produced):
  1. sizes: ch_s.bin = 2*NY*NX*NZ float32; ux/uy/uz_s.bin same size, all zero
  2. spectral structure: only kz=0 (mz=0) nonzero (z-invariant slab);
     mx==NX/2 and mz==NZ-1 entries exactly zero (padBackward convention)
  3. reconstruction: invert the packed spectrum on the padded grid,
     c_rec[i,ix] = sum_mx ch[i,mx,0]*exp(2i*pi*ip(mx)*ix/NXP), and compare
     with the analytic profile tanh((y - y0 - a*cos(kx))/(sqrt(2)*Cn))
  4. orientation: c = -1 at the bottom wall, +1 at the top (light above)
  5. zero crossings at the crest (x=0) and trough (x=-LX/2) vs y0 +/- a
  6. dominant non-DC x-mode is mx=1 (one wavelength in the box), with its
     conjugate partner mx=NX-1 at equal energy (real signal)

Usage:
  python3 test_capwave_ic.py --indir IC_DIR --NY 257 --NX 64 --NZ 5 \
      --LX 3 --LY 5 --LZ 1 --Cn 0.025 --a 0.025 [--y0 2.5] [--light above] \
      [--p_y 0.9]

--p_y (default 0.0) must match the blend used to generate the IC
(gen_ic.py --p_y) and the solver build flag -Dp_y; p_y=0 is the pure
Chebyshev-Gauss-Lobatto grid of the historical case-1-3 campaigns.

Exit code 0 = all gates pass.
"""
import argparse
import cmath
import hashlib
import math
import os
import struct
import sys


def read_ch(path, NY, NX, NZ):
    n = 2 * NY * NX * NZ
    with open(path, "rb") as f:
        data = f.read()
    if len(data) != 4 * n:
        raise SystemExit("SIZE FAIL: %s is %d bytes, expected %d"
                         % (path, len(data), 4 * n))
    vals = struct.unpack("<%df" % n, data)
    ch = [[[0j] * NZ for _ in range(NX)] for _ in range(NY)]
    idx = 0
    for i in range(NY):
        row = ch[i]
        for mx in range(NX):
            col = row[mx]
            for mz in range(NZ):
                col[mz] = complex(vals[idx], vals[idx + 1])
                idx += 2
    return ch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True,
                    help="directory holding ch_s.bin ux_s.bin uy_s.bin uz_s.bin")
    ap.add_argument("--NY", type=int, required=True)
    ap.add_argument("--NX", type=int, required=True)
    ap.add_argument("--NZ", type=int, required=True)
    ap.add_argument("--LX", type=float, required=True)
    ap.add_argument("--LY", type=float, required=True)
    ap.add_argument("--LZ", type=float, required=True)
    ap.add_argument("--Cn", type=float, required=True)
    ap.add_argument("--a", type=float, required=True)
    ap.add_argument("--y0", type=float, default=None,
                    help="mean interface height (default LY/2)")
    ap.add_argument("--light", choices=["above", "below"], default="above")
    ap.add_argument("--p_y", type=float, default=0.0,
                    help="wall-normal grid blend used to generate the IC "
                         "(must match gen_ic.py --p_y and the solver -Dp_y)")
    args = ap.parse_args()
    NY, NX, NZ = args.NY, args.NX, args.NZ
    LX, LY, Cn = args.LX, args.LY, args.Cn
    p_y = args.p_y
    y0 = args.y0 if args.y0 is not None else 0.5 * LY
    a = args.a
    sgn = 1.0 if args.light == "above" else -1.0
    k = 2.0 * math.pi / LX
    w = math.sqrt(2.0) * Cn
    NXP = NX + NX // 2

    ok = True
    chp = os.path.join(args.indir, "ch_s.bin")
    ch = read_ch(chp, NY, NX, NZ)
    sha = hashlib.sha256(open(chp, "rb").read()).hexdigest()
    print("sha256(ch_s.bin) = %s" % sha)

    # 1. velocity files: right size, all zero
    nvel = 2 * NY * NX * NZ * 4
    for nm in ("ux_s.bin", "uy_s.bin", "uz_s.bin"):
        p = os.path.join(args.indir, nm)
        with open(p, "rb") as f:
            d = f.read()
        if len(d) != nvel:
            print("SIZE FAIL: %s is %d bytes, expected %d" % (nm, len(d), nvel))
            ok = False
        elif d.strip(b"\x00"):
            print("FAIL: %s is not all zero (release from rest)" % nm)
            ok = False
        else:
            print("ok: %s all zero (%d bytes)" % (nm, len(d)))

    # 2. spectral structure
    bad_z = 0.0
    bad_nyq = 0.0
    for i in range(NY):
        for mx in range(NX):
            for mz in range(1, NZ):
                v = abs(ch[i][mx][mz])
                if v > bad_z:
                    bad_z = v
            if mx == NX // 2:
                v = abs(ch[i][mx][0])
                if v > bad_nyq:
                    bad_nyq = v
    print("max |ch| at mz>0 (z-invariance): %.3e" % bad_z)
    print("max |ch| at mx=NX/2 (Nyquist):   %.3e" % bad_nyq)
    if bad_z != 0.0 or bad_nyq != 0.0:
        print("FAIL: spectral structure (expected exact zeros)")
        ok = False

    # 3. reconstruction on the padded grid vs analytic
    tw = [[cmath.exp(2j * math.pi * ip * ix / NXP) for ix in range(NXP)]
          for ip in range(NXP)]
    # wall-normal nodes: same p_y blend as gen_ic.py and mod_compFD.cu
    # (p_y=0 = pure Chebyshev-Gauss-Lobatto, historical default)
    y = [0.5 * LY * (2.0 * (1.0 - p_y)
                     * (0.5 - 0.5 * math.cos(math.pi * i / (NY - 1)))
                     + 2.0 * p_y * i / (NY - 1)) for i in range(NY)]
    max_diff = 0.0
    max_imag = 0.0
    c_rec_rows = []
    for i in range(NY):
        acc = [0j] * NXP
        row = ch[i]
        for mx in range(NX):
            if mx == NX // 2:
                continue
            c = row[mx][0]
            if abs(c) < 1e-12:
                continue
            ip = mx if mx < NX // 2 else NXP + (mx - NX)
            wr = tw[ip]
            for ix in range(NXP):
                acc[ix] += c * wr[ix]
        c_rec_rows.append(acc)
        yi = y[i]
        for ix in range(NXP):
            x = LX * (ix / NXP - 0.5)
            ana = sgn * math.tanh((yi - y0 - a * math.cos(k * x)) / w)
            d = abs(acc[ix].real - ana)
            if d > max_diff:
                max_diff = d
            di = abs(acc[ix].imag)
            if di > max_imag:
                max_imag = di
    print("reconstruction: max |Re(c_rec - c_analytic)| = %.3e" % max_diff)
    print("reconstruction: max |Im(c_rec)|              = %.3e" % max_imag)
    if max_diff > 1e-4 or max_imag > 1e-6:
        print("FAIL: reconstruction vs analytic (gates 1e-4 / 1e-6)")
        ok = False
    else:
        print("ok: reconstruction matches analytic profile")

    # 4. orientation at the walls
    c_bot = c_rec_rows[0][NXP // 2].real
    c_top = c_rec_rows[-1][NXP // 2].real
    bot_want, top_want = -sgn, sgn
    db = abs(c_bot - bot_want)
    dt = abs(c_top - top_want)
    print("orientation: c(bottom, x=0) = %+.6f (want %+.1f), "
          "c(top, x=0) = %+.6f (want %+.1f)"
          % (c_bot, bot_want, c_top, top_want))
    if db > 1e-3 or dt > 1e-3:
        print("FAIL: wall orientation (gate 1e-3)")
        ok = False
    else:
        print("ok: orientation (light %s)" % args.light)

    # 5. zero crossings at crest / trough
    def crossing(vals_ix):
        for i in range(NY - 1):
            c0 = c_rec_rows[i][vals_ix].real
            c1 = c_rec_rows[i + 1][vals_ix].real
            if (c0 <= 0.0 < c1) or (c0 >= 0.0 > c1):
                t = -c0 / (c1 - c0)
                return y[i] + t * (y[i + 1] - y[i])
        return None
    yc = crossing(NXP // 2)          # x = 0    (crest)
    yt = crossing(0)                # x = -LX/2 (trough)
    print("zero crossing at crest  x=0:      y = %.6f (want y0+a = %.6f, "
          "diff %.2e)" % (yc, y0 + a, abs(yc - (y0 + a))))
    print("zero crossing at trough x=-LX/2:  y = %.6f (want y0-a = %.6f, "
          "diff %.2e)" % (yt, y0 - a, abs(yt - (y0 - a))))
    # gate note: linear interpolation on the wall-normal grid carries an
    # O(dy^3/w^3) bias (measured ~7e-4 at mid-channel); amplitude/orientation
    # bugs shift the crossing by O(a).
    if yc is None or abs(yc - (y0 + a)) > 5e-3:
        print("FAIL: crest crossing (gate 5e-3)")
        ok = False
    if yt is None or abs(yt - (y0 - a)) > 5e-3:
        print("FAIL: trough crossing (gate 5e-3)")
        ok = False
    if ok:
        print("ok: interface at y0 +/- a")

    # 6. dominant non-DC x-mode
    E = [0.0] * NX
    for i in range(NY):
        row = ch[i]
        for mx in range(NX):
            E[mx] += abs(row[mx][0]) ** 2
    dom = max(range(1, NX), key=lambda m: E[m])
    ratio = E[1] / E[NX - 1] if E[NX - 1] > 0 else float("inf")
    others = max(E[2:NX - 1]) if NX > 4 else 0.0   # mx = 2..NX-2 (incl. conjugates)
    print("x-mode energy: E[0]=%.3e E[1]=%.3e E[NX-1]=%.3e "
          "max others (2..NX-2)=%.3e, dominant non-DC = %d"
          % (E[0], E[1], E[NX - 1], others, dom))
    if dom != 1 or abs(ratio - 1.0) > 0.01 or E[1] < 10 * max(others, 1e-300):
        print("FAIL: dominant mode (want mx=1, conjugate pair balanced, "
              "10x above the rest)")
        ok = False
    else:
        print("ok: single wavelength, conjugate pair balanced (ratio %.4f)" % ratio)

    print("CAPWAVE IC TEST", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
