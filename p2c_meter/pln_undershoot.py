#!/usr/bin/env python3
"""P2(e) confirmation test: OFFLINE analysis of pln_*.bin from the k=0 meter arms.

Decodes the z-plane dumps (wpln_k: raw little-endian float32, NY*NXP values,
row-major y-major: value(i,ix) at 4*(i*NXP+ix)) and measures the undershoot
mass below c=-1 with the same dy weights as wdiag_k. No solver involvement.
"""
import glob, math, os, struct, sys

NY, NXP = 257, 384
HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ["a6m_fix", "a6m_fix2", "a6m_unc", "a6m_unc2"]

# Predicted W per file (order-of-magnitude; acceptance within factor 3)
PRED = {
    ("a6m_fix",  "pln_0.00.bin"): 0.0,
    ("a6m_fix",  "pln_0.50.bin"): 6.5e-5,
    ("a6m_fix",  "pln_1.00.bin"): 3.7e-5,
    ("a6m_fix2", "pln_0.00.bin"): 0.0,
    ("a6m_fix2", "pln_0.50.bin"): 6.2e-4,
    ("a6m_fix2", "pln_1.00.bin"): 2.1e-3,
    ("a6m_unc",  "pln_0.00.bin"): 0.0,
    ("a6m_unc",  "pln_0.50.bin"): 1.16e-2,
    ("a6m_unc2", "pln_0.00.bin"): 0.0,
    ("a6m_unc2", "pln_0.50.bin"): 9.4e-3,
}

def dy_weights():
    y = [2.5 * (1.0 - math.cos(math.pi * i / (NY - 1))) for i in range(NY)]
    dy = []
    for i in range(NY):
        lo = y[i - 1] if i > 0 else y[0]
        hi = y[i + 1] if i < NY - 1 else y[NY - 1]
        dy.append(0.5 * (hi - lo))
    return y, dy

def analyze(path):
    with open(path, "rb") as f:
        data = f.read()
    n = NY * NXP
    assert len(data) == 4 * n, f"{path}: {len(data)} bytes, expected {4*n}"
    vals = struct.unpack("<%df" % n, data)
    _, dy = dy_weights()
    cmin, cmax = min(vals), max(vals)
    n_under = 0; U = 0.0; W = 0.0
    n_over = 0; O = 0.0
    for i in range(NY):
        base = i * NXP
        row_u = 0.0
        for ix in range(NXP):
            c = vals[base + ix]
            if c < -1.0:
                n_under += 1; a = abs(c + 1.0); U += a; row_u += a
            elif c > 1.0:
                n_over += 1; O += (c - 1.0)
        W += dy[i] * row_u
    return n, cmin, cmax, n_under, U, W, n_over, O

def main():
    out = []
    def p(s=""):
        print(s); out.append(s)
    p("P2(e) pln undershoot analysis (offline; float32 decode exact, sums in f64)")
    p("grid: NY=%d NXP=%d, y_i=2.5*(1-cos(pi i/(NY-1))), dy_i=0.5*(y[i+1]-y[i-1]) clamped" % (NY, NXP))
    p("")
    p("%-8s %-15s %6s %10s %10s %6s %12s %12s %6s %12s" %
      ("arm", "file", "n", "min(c)", "max(c)", "n<-1", "U=sum|c+1|", "W=sum dy|c+1|", "n>1", "O=sum(c-1)"))
    rows = []
    for arm in ARMS:
        for path in sorted(glob.glob(os.path.join(HERE, arm, "pln_*.bin"))):
            name = os.path.basename(path)
            n, cmin, cmax, nu, U, W, no, O = analyze(path)
            pred = PRED.get((arm, name))
            p("%-8s %-15s %6d %10.6f %10.6f %6d %12.6e %12.6e %6d %12.6e" %
              (arm, name, n, cmin, cmax, nu, U, W, no, O))
            rows.append((arm, name, W, pred))
    p("")
    p("predicted-vs-measured W (acceptance within factor 3; predicted 0 means '~0'):")
    for arm, name, W, pred in rows:
        if pred is None:
            p("  %-8s %-15s measured W=%.6e  predicted: (not in table)" % (arm, name, W))
        elif pred == 0.0:
            p("  %-8s %-15s measured W=%.6e  predicted ~0  ratio: n/a (measured %s)" %
              (arm, name, W, "~0" if W < 1e-12 else "NONZERO"))
        else:
            p("  %-8s %-15s measured W=%.6e  predicted %.3e  ratio=%.2f" %
              (arm, name, W, pred, W / pred if pred else float('nan')))
    with open(os.path.join(HERE, "pln_undershoot.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    p("")
    p("wrote pln_undershoot.txt")

if __name__ == "__main__":
    main()
