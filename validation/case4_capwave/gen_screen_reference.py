#!/usr/bin/env python3
"""gen_screen_reference.py -- generate the case-4 screening reference curves
with the exact Prosperetti oracle (prosperetti.py, Talbot M=96 r=22):

  case4_reference_A.txt        arm A params (matched, Re=31.62), a0=0.025
  case4_reference_A_a005.txt   arm A params, a0=0.05
  case4_reference_A_re10.txt   arm A params but mu1=mu2=1/10 (Re=10), a0=0.025

tau = omega0*t up to 27.5, dtau 0.01 (same grid as synth_run_A/case4_reference_A.txt).
Pure stdlib (imports prosperetti, which is pure stdlib). Runs anywhere.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prosperetti

# Re=10 variant of arm A: same inviscid omega0 (omega0 is inviscid-exact),
# faster viscous decay (mu = 1/10).
prosperetti.ARMS["A_re10"] = dict(prosperetti.ARMS["A"], mu1=0.1, mu2=0.1)

JOBS = [
    ("A", 0.025, "case4_reference_A.txt"),
    ("A", 0.05, "case4_reference_A_a005.txt"),
    ("A_re10", 0.025, "case4_reference_A_re10.txt"),
]


def main():
    for arm, a0, out in JOBS:
        path = os.path.join(HERE, out)
        prosperetti.generate(arm, a0, 27.5, 0.01, path)
        w = prosperetti.omega0(prosperetti.ARMS[arm])
        print(f"{out}: arm={arm} a0={a0} omega0={w:.12g}")


if __name__ == "__main__":
    main()
