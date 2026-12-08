#!/usr/bin/env python3
"""make_case3_figures.py -- publication figures for validation case 3.

Plotting only; no metric code. The plane reader and the wall-normal node
construction mirror analysis.py exactly (analysis.py keeps them inline in
run_case2/3/4): nodes at analysis.py:66-67, plane read at analysis.py:72
(np.fromfile float32, reshape(NY, NXP), NXP = 3*NX//2, p_y = 0 Chebyshev).

Outputs:
  reference/r4_plus50pct/case3_snapshots.png   (8 ferried r4 plane cuts)
  reference/case3_com_trajectory.png           (both legs' reference ycg.txt)

Run from validation/ with the anaconda python:
  python3 case3_detachment_rise/make_case3_figures.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent          # case3_detachment_rise/
REF = HERE / "reference"

# case-3 gate configuration (case3_r4_plus50pct.json compile_time)
NY, NX, NZ = 257, 156, 78
NXP = 3 * NX // 2                                # 234
LX, LY = 3.0, 5.0

# analysis.py:66-67 (p_y = 0 Chebyshev--Gauss--Lobatto), analysis.py:67 x-nodes
y = LY * 0.5 * (1.0 - np.cos(np.pi * np.arange(NY) / (NY - 1)))
x = LX * (np.arange(NXP) / NXP - 0.5)

STAMPS = ["00.00", "02.00", "20.03", "31.80", "39.81", "40.06", "41.07", "49.83"]
FERRY = HERE / "pln_ferry_r4"


def read_pln(path):
    # analysis.py:72
    return np.fromfile(path, dtype=np.float32).reshape(NY, NXP)


def make_snapshots():
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.2), sharey=True)
    for ax, stamp in zip(axes.ravel(), STAMPS):
        p = FERRY / f"pln_{stamp}.bin"
        c = read_pln(p)
        ax.pcolormesh(x, y, c, cmap="RdBu_r", vmin=-1.0, vmax=1.0,
                      shading="auto")
        ax.contour(x, y, c, levels=[0.0], colors="k", linewidths=0.9)
        ax.set_title(f"t = {stamp}")
        ax.set_xlabel("x")
    for ax in axes[:, 0]:
        ax.set_ylabel("y")
    fig.suptitle("Case 3, r4 (detached) leg: axial-plane phase field $c$")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = REF / "r4_plus50pct" / "case3_snapshots.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)
    return [f"pln_{s}.bin" for s in STAMPS]


def make_com():
    legs = [("r2_plus2pct", "r2_plus2pct (attached leg)"),
            ("r4_plus50pct", "r4_plus50pct (detached leg)")]
    data = {}
    for d, _ in legs:
        t, ycg, vol = np.loadtxt(REF / d / "ycg.txt", unpack=True)
        data[d] = (t, ycg, vol)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    for d, lab in legs:
        t, ycg, vol = data[d]
        a1.plot(t, ycg, label=lab)
        a2.plot(t, vol, label=lab)
    a1.axvline(31.8, ls=":", color="k")
    a1.axvline(40.06, ls=":", color="k")
    a1.set_xlabel("t"); a1.set_ylabel("<y>_cg")
    a1.legend()
    a1.set_title("(a) center-of-gravity height")
    a2.axhline(2.1153, ls=":", color="k")
    t2, _, v2 = data["r2_plus2pct"]
    i = int(np.argmin(np.abs(t2 - 8.75)))
    a2.plot(t2[i], v2[i], "o", color="k")
    a2.set_xlabel("t"); a2.set_ylabel("V_drop")
    a2.legend()
    a2.set_title("(b) drop volume")
    fig.suptitle("Case 3 reference runs: both legs, shared configuration")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = REF / "case3_com_trajectory.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    used = make_snapshots()
    make_com()
    print("planes read:", ", ".join(used))
