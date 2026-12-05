# k=0 budget-meter campaign: spec (a6 static pair, P2(d))

Goal: read the mass-leak injection mechanism directly out of the code, on the
a6 static pair (flow off, matched density), where the two configurations
differ by a measured factor 40x in per-step M_int_w drift while their physical
trajectories agree to ~4 digits. The meter (mod_meter.cu) logs, once per time
step, an exact float64 per-term attribution of the mass-carrying k=0 mode
update next to the GPU's float32 values. Measurement only, no math change.

## Why this instrument

Verified against the source (main = ccdbaf2 at the time of writing):

- The k=0 column is closed: per-Fourier-mode solves (LU_th_k/LU_ch_k, double
  precision, no pivoting, FD wall rows built in) and pointwise spectral rhs
  assembly. The per-row k=0 coefficient is element 0 of each spectral row.
- The float32 roundings sit at exactly three places: the f32 rhs terms
  (post-FFT), and both solve outputs (db2flbuffer rounds th, then c_new).
- The meter rebuilds M_th = fac*LH + f1*RH and M_c = g_c*LH + RH in float64
  from the SAME host matrices the solves use (L2_h/R2_h, FD_h incl. the table
  vs fallback decision), factors them once, and precomputes the adjoint
  vectors; per step it is ~10 dot products of length NY + two precomputed-LU
  solves. Negligible cost.
- The adjoint budget math is validated in the 1D replica (meter_k0.py): the
  per-term sum reproduces w^T c_new to 1.4e-15 for both row types at both dt.

Replica findings going in (indicative only; the real-code meter decides):
exact-arithmetic operator structure does NOT produce the 43x suppression
(f64 conserves to ~1e-16/step on smooth states; with wall-contact states the
BC-driven per-step flux is config-dependent but only ~2x, not 40x), and the
1D f32 pipeline wanders with unstable sign, not the law. Whatever carries
the 40x lives in the stages the 1D replica does not contain (the xz-FFT
round-trips feeding the k=0 rhs) - which the meter captures by construction,
because it gathers the actual post-FFT k=0 values.

## Commits (two, strictly sequenced)

1. Meter commit: new file code/src/mod_meter.cu + 4 small hook edits
   (head.h declarations; k0_meter_init call in main.cu after setDiagDir;
   k0_meter_destroy in the outro; k0_meter_hookA at the end of nonlinear()
   between the rhs assembly and the history copy; k0_meter_hookB in
   main_int after LU_ch). Suggested message:
   "CH: k=0 budget meter (measurement only): per-step exact f64 per-term attribution of the k=0 mode update"
2. Table-row commit (AFTER stage 1 has run): the NY257/dt5e-5 wall row from
   row_NY257_dt5e-5.c into mod_compFD.cu. Suggested message:
   "CH: add NY257/dt5.0e-5 wall row (a6 static-pair unconfound arm)"
   The stage-1 fd3 arm must be built WITHOUT this row (it is the fallback
   arm); the runner enforces this (stage1 refuses if the row is present).

## Arms (all: NY=257 NX=256 NZ=129, Cn=0.025, LX/LY/LZ=5, Re=50, rho_r=1,
## th_s=50, Bo=0, t_tot=1, dt_mp=0.05, dt_rms=0.005, dt_pln=0.5, dt_bin=50)

| arm    | binary   | dt       | wall rows | stage | question |
|--------|----------|----------|-----------|-------|----------|
| a6m_fix| a6mfix   | 2.5e-4   | 5-point (design row) | 1 | the law arm, metered |
| a6m_fd3| a6mfd3   | 5.0e-5   | 3-point fallback    | 1 | the 43x-suppressed arm, metered |
| a6m_unc| a6munc   | 5.0e-5   | 5-point (new row)   | 2 | unconfound: dt vs rows |

Runner: run_meter_a6m.sh stage1 | stage2 (on the cluster, clean tree, after
push+pull; it asserts the expected wall-row state per arm and the presence of
diag_k0.txt/diag_v_int.txt, and prints the k0 row counts).

Cost: t_tot=1 at dt2.5e-4 (~4e3 steps) + dt5e-5 (~2e4 steps) + dt5e-5 (~2e4
steps). Minutes-scale on the B200 per arm (the original a6 arms ran t_tot=1).

## Reading diag_k0.txt (columns)

n t wc_old B_cdt B_aux2 B_Nt B_Np B_thb B_tht B_chb B_cht wc_exact wc_ref
wc_ref_gt wc_gpu asmb_max imag_max

- wc_old -> wc_gpu is the actual per-step drift of the k=0 mass functional
  (proportional to M_int_w; the FFT normalization is not applied).
- (wc_ref - wc_old): what the ACTUAL f32 rhs (post-FFT, post-assembly)
  demands in exact arithmetic. If this carries the law/the 40x, the leak is
  in the rhs pipeline (FFT round-trips, assembly), and the B_* columns say
  WHICH term (c/dt, N_t, N_{t-1}, or the wall-data rows).
- (wc_gpu - wc_ref_gt): ch-solve stage residual (db2flbuffer(c_new) + f64
  solve-order differences, the latter ~1e-13).
- (wc_ref_gt - wc_ref): th-stage residual (db2flbuffer(th) propagated).
- (wc_exact - sum from the GPU rhs strip) = (wc_ref - wc_exact): assembly
  rounding; asmb_max is its pointwise witness.
- imag_max: max |Im| of the gathered k=0 coefficients (pure FFT-rounding
  noise witness; should sit at f32 ulp of the row sums).

## Decision table (what result implies what)

- If (wc_ref - wc_old) per step ~ the law rate on a6m_fix and one B_* term
  dominates and differs 40x between the arms: the leak is that rhs term's
  k=0 coefficient (FFT round-trip of that term), mechanism-class #5, and the
  unconfound arm says whether dt or rows organize it.
- If instead (wc_gpu - wc_ref_gt) carries the law: the leak is the f32
  output rounding (db2flbuffer) of the solve, and the 40x must come from how
  that rounding interacts with dt/rows (then k=0 in float64 end-to-end is
  the fix candidate to replica-test).
- If neither column carries it: state it plainly and re-examine (the meter
  would then be missing a pathway; do not infer, report).

## Cautions

- Never write into the campaign results dirs (out_s54*, out_s90*); meter run
  output goes to $REPO/p2c_meter/ only, then sync back to the Mac.
- Push before building on the cluster (protocol).
- If any build fails, report the compiler error verbatim; do not patch kernel
  logic or constants on the cluster.
- The meter writes one row per step for every future run of this code
  (always-on, like M_int_w). diag_k0.txt is ~20000 rows for a t_tot=1/dt5e-5
  run; harmless, but do not commit run outputs.
