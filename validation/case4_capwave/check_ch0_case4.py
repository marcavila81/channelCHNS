#!/usr/bin/env python3
"""check_ch0_case4.py -- definitive solver-side IC rung for case 4.

Compares the solver's initial c-field dump ch0.bin (written by a 1-step
run started from the case-4 restart IC) against the IC file ch_s.bin it
was seeded with.  Both files use the same packed spectral format
(NY*NX*NZ float2 = complex64, little-endian, row-major) produced by
gen_ic.py's padBackward packing; the round trip through the solver's
initCh restart branch must reproduce the coefficients to float32 storage
precision.  Case-2 calibration: max abs err 1.3e-4 on the same machinery.

Pure standard library: runs anywhere (Mac, server, cluster head node).

Usage:
  python check_ch0_case4.py --ch0 <run>/ch0.bin --ch-s ch_s.bin [--tol 5e-4]
"""
import argparse
import math
import struct
import sys


def read_f2(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) % 8:
        print("ERROR: %s: size %d not a multiple of 8 (float2)" % (path, len(data)))
        sys.exit(1)
    vals = struct.unpack("<%df" % (len(data) // 4), data)
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ch0", required=True, help="solver initial dump ch0.bin")
    ap.add_argument("--ch-s", required=True, help="IC file ch_s.bin it was seeded with")
    ap.add_argument("--tol", type=float, default=5e-4,
                    help="max abs err gate (default 5e-4; case-2 calibration 1.3e-4)")
    args = ap.parse_args()

    a = read_f2(args.ch0)
    b = read_f2(args.ch_s)
    if len(a) != len(b):
        print("ERROR: size mismatch: %s has %d float2, %s has %d"
              % (args.ch0, len(a) // 2, args.ch_s, len(b) // 2))
        sys.exit(1)

    mx = 0.0
    s2 = 0.0
    scale = 0.0
    for i in range(len(a)):
        d = a[i] - b[i]
        ad = abs(d)
        s2 += d * d
        if ad > mx:
            mx = ad
        if abs(b[i]) > scale:
            scale = abs(b[i])
    n = len(a) // 2
    rms = math.sqrt(s2 / len(a))
    print("float2 count: %d (NY*NX*NZ complex)" % n)
    print("max |coeff| in ch_s: %.6e" % scale)
    print("max abs err  : %.4e" % mx)
    print("rms abs err  : %.4e" % rms)
    print("max err / max|coeff|: %.3e" % (mx / max(scale, 1e-300)))
    ok = mx <= args.tol
    print("GATE: max abs err <= %.1e : %s" % (args.tol, "PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
