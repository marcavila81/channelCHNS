#!/usr/bin/env python3
"""gen_armD_reference.py -- generate case4_reference_D.txt (case-4 arm D).

Arm D extends the gate arm series to a strong viscosity contrast:
rho_r = 0.8, mu_r = 0.1, Bo = 0.20 (We = 1), all else identical to arms
B/C (Re = 31.62, a0 = 0.025, lambda = 3, light phase on top, release from
rest). prosperetti.py is FROZEN: this wrapper only registers arm D in its
ARMS table (same pattern as gen_screen_reference.py's A_re10) and calls
the same generate() path with the same table geometry as arms A/B/C
(a0=0.025, tau_max=27.5, dtau=0.01, Talbot M=96, r=22).

Generate on the same platform as the frozen A/B/C curves (the cluster;
macOS libm differs at the 1e-7 abs level through the Talbot exp(r)
cancellation), then sync the file back:
  python3 gen_armD_reference.py            # writes case4_reference_D.txt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prosperetti  # frozen; do not edit

prosperetti.ARMS["D"] = dict(rho1=0.8, rho2=1.0,
                             mu1=0.1 / prosperetti.RE_CASE4,
                             mu2=1.0 / prosperetti.RE_CASE4,
                             sigma=1.0, g=1.0, k=prosperetti.K_CASE4)

if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "case4_reference_D.txt"
    prosperetti.generate("D", 0.025, 27.5, 0.01, str(out))
    w = prosperetti.omega0(prosperetti.ARMS["D"])
    print(f"case4_reference_D.txt: arm=D a0=0.025 omega0={w:.12g}")
