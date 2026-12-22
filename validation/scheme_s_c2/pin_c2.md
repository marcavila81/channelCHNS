# pin_c2.md — CUDA C2: wall rows (fd_wall_rows + wall Neumann data). FROZEN pre-code. 2026-12-22 late.

Derivation of record: canvas §16 (v1, with the pre-pin F_y correction — the certified
k=0 units keep up_zero=False; the F_y drop is the G-Da-2 up_zero arm only).

## Frozen config (registered, NOT re-gridded — anchor values of the certified chain)

NY=257 (head.h default; the certified NY), NX=256, NZ=129; params from p2c_compact.PARAMS
(frozen module 4ad9cee0…): LY, Cn, dt=5e-5, Re, rho_r, mu_r=0.1 (C-C4 reference), d_im.
y-grid: HOST-computed (y_map), passed to the device as INPUT — the device never
recomputes the transcendental grid (the C++ side derives nothing, C1 rule).

## Units (6, from the certified C-D machinery, deterministic seed 41)

For (cfg, k, up_zero) in:
  U1 (bulk, 100, False)      U2 (attached, 100, False)
  U3 (bulk, 0, False)        U4 (attached, 0, False)
  U5 (bulk, 100, True)       U6 (attached, 100, True)
the certified state = the C-D power-iteration seed (random.seed(41), uniform(-.5,.5)
complex per component, normalized — run_cd.power_pass verbatim); the golden wall data =
the d0/d1 the certified composed map (run_cd.py make_step, chain of record) computes on
that state: ht = 2u − 0.5·u⁻ (u = state rows NY..2NY−1, u⁻ = rows 5NY..6NY−1);
Phi via d2_apply/d1_apply and base_fields coefficients; Fy = −UP·d1_apply(Phi), zeroed
iff up_zero; d0 = −1j·k·μ̃_w,0·Σ_{a<3} FD0[a]·h_t[a] + Fy[0];
d1 = −1j·k·μ̃_w,1·Σ_{a<3} FD1[a]·h_t[NY−3+a] + Fy[NY−1]; FD0=FD[0:3], FD1=FD[7:10].
FD coefficients: computed ON DEVICE from y (the new C2 content); golden from
p2c_compact.fd_wall_rows — identical algebra, fp64 deterministic.

## Gates (20; bit-exact class, no tolerance bands — fp64 deterministic both sides)

Per unit (18): G-C2a FD bits (device 10 entries vs golden, bit-exact);
G-C2b d0 bits; G-C2c d1 bits.
Structural (2, on U3/U4): G-C2d k=0 balance: the −ik·μ̃·Σ term contributes exactly
±0.0 components so d0/d1 are bit-equal to the F_y-only golden (NOT zero).

## Pre-registered predictions (findings; falsified = recorded, never tolerance-widened)

P-C2a: 20/0 first build. P-C2b: FD bit-exact on all units. P-C2c: k=0 units d0=Fy[0],
d1=Fy[NY−1] bit-exact (μ̃·Σ term exactly annihilated by k=0). P-C2d: dry-audits (build
wiring: mod_wall.cu TU include/macro closure; stream plumbing: dump token-walk) clean
BEFORE any cluster build. P-C2e: μ̃_w values bit-equal R.base_fields()['mu_eff_w'].

## Build (template; final -arch from the card's compute_cap; two-TU + -D convention from C1)

nvcc -fmad=false -O2 -DNY=257 -DNX=256 -DNZ=129 test_c2_wall.cu mod_wall.cu -o test_c2_wall -I. -arch=sm_<cap>

## Discipline

FAIL feeds diagnosis/amendment BEFORE the certificate; no tolerance widening (a bit-exact
gate has no tolerance to widen). Golden values Python-side BEFORE any cluster build; dump
carries kernel inputs (device derives nothing); simulators (kernel + parser) bit-exact
pre-cluster; one-paste block per the relay-minimization protocol (git included, Code-side).
