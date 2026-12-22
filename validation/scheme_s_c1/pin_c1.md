# pin_c1 — C1 (P,q) pressure-solve kernel forms pin (FROZEN; 2026-12-22)

Derivation of record: canvas §15 (C1 derivation v1, written BEFORE this pin and
before any kernel code). Replica of record: frozen p2c_compact.py
(4ad9cee0086220865c93800432e500826c73b572bf99a0b62713f9dc7569be80) + the run_c4.py
(P,q) machinery (build_pq/band_factor/band_solve, pinned via c4run_state.json
839c295980e4ab9d5c7c486f4f51a8ffe385ea767b43697b25015dfb9611bcb9).

## Frozen discrete forms (verbatim §15.2)
- Interleaved x = [q_0,P_0,...], dim n2 = 2*NY; bandwidth (6,6); storage 13/row.
- Even rows 2i: M[2i][2j] = LH1[i][j] (j in i-1..i+1); M[2i][2j+1] = -RH1[i][j]
  (j in i-2..i+2). Single-source entries, no accumulation.
- Wall rows 1 and n2-1: M[1][2a+1] = FD0[a], M[n2-1][2(NY-3+a)+1] = FD1[a], a=0..2.
- Odd interior rows 2i+1 (i=1..NY-2): M[r][2j] = RH1[i][j]*rhoinv[j];
  M[r][2j+1] = -k2*LH1[i][j]*rhoinv[j], j in i-2..i+2.
- k=0 gauge pin: row 3 -> P_1 = 0 (M[3][3] = 1, all other entries 0, rhs[3] = 0).
- Elimination/substitution order = band_factor/band_solve verbatim (pivot =
  A[k][k]; i = k+1..k+6; j = k+1..k+12 ascending; forward j = i-6..i-1; back
  j = i+1..i+12, division last).
- Compile flag for gate builds: -fmad=false on this TU (canvas 15.4).

## Golden anchors (Python-side, precomputed BEFORE the cluster build)
- Configs: bulk (y_int=0.75), attached (y_int=1e-3); mu_r=0.1, NY=257.
- k=100: kappa_pq bulk 2.934211e9 / attached 4.617150e9, minpiv 3.333375e-1.
- k=0 pinned: kappa 1.862e9 / 2.107e9, minpiv 1.721e-1 / 2.395e-1.
- Golden values file: golden_c1_pq.json (band entries + LU + pivots + sample
  solve), sha in c1_stage_shas.txt.

## Gates
G-C1a assembly row-exact (device AB bit-equal to build_pq, both configs,
k in {0,100}); G-C1b LU row-exact (factors + pivots bit-equal; kappa/minpiv
exact-match the anchors above); G-C1c solve band (residual <= max(1e-10,
100*eps*kappa)); G-C1d k=0 pin structural (row 3 identity, rhs[3]=0);
G-C1e dense contingency never fires.

## Predictions
P-C1a bit-exact G-C1a/G-C1b first build; P-C1b k=0 minpiv bit-equal;
P-C1c residuals 1-2 orders under the floor. Falsification = finding;
bit-gate FAIL = process defect (amendment, never tolerance widening).

## Scope
C1 certifies the KERNEL SEMANTICS (assembly + LU + solve + pin) against the
frozen replica. Integration into the full step (rhs plumbing, d data, calling
context) is C2-C8 scope. No accuracy claim beyond the gates.
