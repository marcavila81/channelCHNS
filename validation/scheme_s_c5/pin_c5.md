# pin_c5 — NS predict/correct device chain (frozen pre-code)

Status: FROZEN before mod_nsvel.cu / test_c5_nsv.cu are written. Canvas sec 18
is the derivation; this pin is the contract of record for the C5 stage. Any
change after freeze = numbered amendment (layout-class amendments caught by
the sims pre-code, as in C3).

## 1. Scope (register row C5, canvas sec 14.2)

NS predict/correct at single wavenumber k: M_v band assembly + factor,
P-source b (h/dt + comm + div(F'/rho) QUOTIENT-FIRST), wall rows d0/d1,
(P,q) rhs2 pack + solve (C1-certified PQ_solve_k), Pn extraction, velocity
rhs bu/bv, D1P subtractions, un/vn solves, k=0 constraint reduction.
Force is OFF: C7 activates it by changing inputs only. Phi/F' generation is
C6/C7 content; F' enters C5 only as the dump vectors FX/FY (zero by
convention here).

## 2. Conventions of record

1. FORCE-OFF = zero-VECTOR inputs. Fx = Fy = [0j]*NY are INPUTS (dump
   sections FX/FY); the not-up_zero branches are ACTIVE: fqx/fqy, dfqy,
   divFr, the b += divFr line, the d0 += Fy[0] / d1_ += Fy[NY-1] lines and
   the lFx/lFyv additions are ALL COMPUTED, no branch skips. Rationale: with
   Fy = (0,0), the additions are bit-identical normalizations (-0.0 -> +0.0)
   on both golden and device sides; this retires the k=0 +/-0.0 hazard that
   C2 never exercised. (P-C5g: values equal the certified up_zero path,
   max|diff| == 0.0, asserted runner-side.)
2. TWO BAND LAYOUTS, both byte-frozen in the dump:
   - UNIFORM slot rule (pin_c3 amendment 3): slot s of row i =
     dense[i][i-ml+s], 0.0 out of range. Sections LH1U/RH1U/LH2U/RH2U and
     factor goldens LU1G/LU2G. Consumers: the C3-certified kernels only
     (lu_factor3_k/lu_factor5_k/solve3_k/solve5_k/rhmv5_k/lhmv3_k/ksub_k).
   - PACKED-EDGE (production init_cfd layout): j0LH(i) = l-(i-1) + r-(i+1)
     + i-1 with l = max(i-1,0), r = min(i+1,NY-1); j0RH(i) = l-(i-2) +
     r-(i+2) + i-2 with l = max(i-2,0), r = min(i+2,NY-1); value 0.0 for
     out-of-range columns. Sections LH1P/RH1P. Sole consumer:
     PQ_solve_k (C1-certified against exactly this layout, run_golden_c1
     lines 151-158 = mod_compFD.cu verbatim). Interior rows are
     value-identical between the layouts; only edge rows differ.
   NEVER feed a PQ_solve_k band from the UNIFORM sections or a C3 kernel
   from the PACKED sections.
3. k=0 CONSTRAINT REDUCTION (verbatim make_step): v and vm slaved to [0j]
   BEFORE ht/hy are formed, so hy == [+0.0j]*NY exactly at k=0; Pn == [0j]
   (PQ solve SKIPPED, PQY2 dumped as zeros); vn == [0j] (solve5 SKIPPED);
   rhs2[3] = 0j (gauge pin rhs); the u-channel keeps the FULL chain
   including the (1j*0)*lP subtraction and the bu/bv wall zeroing.
4. Pn extraction (y2[2i+1] odd rows) is TEST-SIDE plumbing in C5 (device
   kernel pnscatter_k in the test TU); it becomes device content in the
   C8 module. Registered so C8 re-scopes, not re-derives.
5. ANCHORS: kap_uv/minpiv bit-exact vs the C-C4 recorded anchors (run_cd
   C4 dict) for the two k=100 units — G-Da-3 reproduction, asserted in the
   runner BEFORE the dump is written (run_golden_c5 sha e92c633c...).
6. STATES: seed-41 pattern (run_golden_c3 discipline, config-independent);
   ht = [2u - 0.5*u^-], hy = [2v - 0.5*v^-] verbatim; at k=0 hy is the
   zero vector by convention 3.
7. C4-CLOSURE ERRATUM (narrowing): C1 certified the (P,q) matrix build,
   banded factor and solve, and rode the rhs2 bytes as golden INPUT. The
   rhs-side PIN PLACEMENT (rhs2[2i+1] = b2[i], rhs2[1] = d0 wall-data slot,
   rhs2[2NY-1] = d1_, rhs2[3] = 0 gauge) is DEVICE CONTENT certified here
   (G-C5d / G-C5h), not by C1. C4 stays CLOSED-BY-C1 for
   matrix/factor/solve; the rhs contract narrows accordingly.
8. Chain order is run_cd make_step verbatim (d2hy -> comm -> dhy -> b ->
   fqx/fqy -> dfqy -> divFr -> b -> wall d0/d1 -> b2 = lh1_mv(b) -> rhs2 ->
   Pn -> dp/lP -> wu/bu -> wv/bv -> un/vn). Note b2 uses LH1 (the (P,q)
   equation's y-operator), NOT LH2; lP/dp/bu/bv use LH2.

## 3. Kernel map (mod_nsvel.cu, NEW; all (k,i)-grid, h = i*NX*NZ + k,
blk(1,NY)/grid(1,1) in the C5 test = the k=0 column; C8 reuses at full width)

| run_cd line (verbatim source)          | device kernel          | notes |
|----------------------------------------|------------------------|-------|
| Mv assembly + wall identity rows       | mv_assem5_k <<<1,1>>>  | g0dt = G0/DT double arg; Mv[i][c] = (g0dt*rho[i] + mu_t[i]*K2)*LH2slot - mu_t[i]*RH2slot (literal CPython op order: complex-free reals); rows 0/NY-1 identity +0.0 |
| LUv = band_factor(Mv,2,2)              | lu_factor5_k (C3)      | in place on a COPY of mv_d; G-C5b gate |
| (1j*K*ht + dhy)/DT + comm              | bsrc_k                 | (1j*K) = complex_mul((0,1),(K,0)) literal; /DT = _Py_c_quot; comm = complex_mul(commc, d2khy) |
| fqx/fqy = F * rhoinv                   | fqscale_k              | complex_mul((x,y),(m,0)): real = x*m - y*0.0, imag = x*0.0 + y*m |
| divFr = 1j*K*fqx + dfqy; b += divFr    | divfr_k                | (1j*K) literal then complex_mul, then two complex adds, left-assoc |
| wall d0/d1 + FD                        | wall_rows_k (C2)       | htw gathered host-side from ht (6 complex), fy0=fyn=(0,0), upz=0; FDout[10] feeds PQ_solve_k |
| rhs2 pack + gauge                      | pack_rhs2_k <<<1,1>>>  | rhs2 cudaMemset zero-init (+0.0 bits); rhs2[2i+1] = b2S[i*S] for i=1..NY-2; rhs2[1] = d0; rhs2[2NY-1] = d1_; K2==0: rhs2[3] stays 0 |
| y2 = sq.solve(rhs2); Pn = y2[2i+1]     | PQ_solve_k (C1) + pnscatter_k <<<1,1>>> | PQ skipped at K2==0 (PnS memset zeros); Pn extraction = test-side (convention 4) |
| dp = d1_apply(Pn)                      | rhmv5_k + solve3_k (C3)| RH1 uniform + LU_LH1 |
| lP = lh2_mv(Pn)                        | lhmv3_k (C3)           | LH2 uniform |
| wu = rho*ht/DT; wv = rho*hy/DT         | scale_dt_k             | complex_mul((rho,0),(z)) then _Py_c_quot /DT |
| bu = lh2_mv(wu) - 1j*K*lP              | lhmv3_k (C3) + busub_k | (1j*K) literal, complex sub |
| bu += lh2_mv(Fx); bu[0]=bu[NY-1]=0j    | lhmv3_k (C3) + badd_wz_k | out += add then out[0] = out[(NY-1)*S] = (+0.0,+0.0) |
| bv = lh2_mv(wv) - ldp                  | lhmv3_k (C3) + bsub_k  | PLAIN complex sub — do NOT reuse ksub_k (bit hazard) |
| bv += lh2_mv(Fy); bv walls = 0j        | lhmv3_k (C3) + badd_wz_k | |
| un = band_solve(LUv,bu); vn (k>0)      | solve5_k (C3)          | vn SKIPPED at K2==0: memset +0.0 zeros |

Reused certified kernels (NO re-gate, C3/C1/C2 closed): lu_factor3_k,
lu_factor5_k, solve3_k, solve5_k, lhmv3_k, rhmv5_k, ksub_k (NOT for bsub),
wall_rows_k, PQ_solve_k. Setup factors: LU_LH1 = lu_factor3_k on LH1U in
place; LU_LH2 = lu_factor5_k on the 3->5-slot index-shift expansion of LH2U
in place (C3 pattern).

## 4. Dump layout (c5_golden_dump.txt, sha a3310fe1f449fa1d5ac6521d74c0801af3f3f818b50b2866d077e7e48755f4cb, 757646 B)

GLOBAL: NY; sections Y, LH1U, RH1U, LH2U, RH2U (uniform reals), LH1P, RH1P
(packed reals), LU1G, LU2G (factor goldens). Per unit: K, K2, MUW0, MUW1,
KAPUV, MINPIV (header reals); sections RHO, RHOINV, MUT, MV, LUV (uniform
5-slot reals — the G-C5a/G-C5b goldens), COMMC, FX, FY, HT, HY, RHS2, PQY2,
UN, VN (complex). Two token pairs per complex boundary everywhere. Golden
JSON: golden_c5_nsv.json (sha 4220d89c65d7e0d1
ee5984f092375c1e3a10d2b773c7a40e5a2f13a353397469).

## 5. Units and states

bulk_k10000, attached_k10000 (anchors, G-Da-3), bulk_k0_pin,
attached_k0_pin. States: seed 41, config-independent; bulk y_int = 0.75,
attached y_int = 1.0e-3; MU_R = 0.1, DT = 5e-5, G0 = 1.5 (run_cd constants).
Recorded k=100 anchors: kap_uv bulk 17815760.1595621, attached
10021155.422855875, minpiv_uv 1.0 both. Runner-observed k=0 kap_uv:
17815560.16 / 10021042.95 (no mu_t*K2 term; bit values in the dump).

## 6. Gates (30) and predictions

Per unit (4): G-C5a MV bits, G-C5b LUV bits, G-C5c KAPMIN bits (host
recompute, C1 G-C1b pattern: max/min over center-column diagonals of the
factored band, bitwise vs dump header), G-C5d RHS2 bits, G-C5f UN bits,
G-C5g VN bits — 24. G-C5e PQY2 bits, k>0 units only — 2. G-C5h STRUCT k0
(vn all +0.0 bits AND rhs2[3] == +0.0 bits), k=0 units only — 2. GLOBAL:
G-C5i LU1 bits, G-C5j LU2 bits — 2. TOTAL 30.
PREDICTIONS (pre-registered): P-C5a first build NVCC_RC=0, 30/0, EXIT 0;
P-C5b k=0 units show vn == 0 and rhs2[3] == 0 structurally (G-C5h);
P-C5c no first-mismatch diagnostic lines anywhere (P-C5c == clean pass);
P-C5d warning count in the scanf unused-result class only (no new warning
classes from mod_nsvel.cu); P-C5e PQY2 bit-exact on the two k>0 units.
FAIL-only first-mismatch diagnostics (C3 v4 cmp2col pattern) throughout.
STOP on: any sha/byte mismatch, any security hit, control failure, origin
mismatch, ANY tracked modification outside the staged set, NVCC_RC != 0,
any gate FAIL, push failure.

## 7. Ship plan (LAYOUT-FROM-TREE: C1/C2/C3 precedent)

NEW files only, five transports: code/src/mod_nsvel.cu, code/src/
test_c5_nsv.cu, validation/scheme_s_c5/pin_c5.md, validation/scheme_s_c5/
c5_stage_shas.txt, validation/scheme_s_c5/c5_golden_dump.txt. Cluster
mkdir -p validation/scheme_s_c5. NEVER re-ship mod_deriv3.cu / mod_wall.cu
/ mod_pq.cu (already at origin/scheme-s tip a9229cfe...); NEVER copy head.h;
build in code/src with -I. NEVER build at repo root.
BUILD: nvcc -fmad=false -O2 -DNY=257 -DNX=256 -DNZ=129 test_c5_nsv.cu
mod_nsvel.cu mod_deriv3.cu mod_wall.cu mod_pq.cu -o test_c5_nsv -I.
-arch=sm_<cap>. Expected origin/scheme-s tip before block: a9229cfe
b3d2d159f2dc5f0813dbe43cdf168860. Commit message: "C5: NS predict/correct -
M_v bands + velocity solves + k=0 reduction (canvas sec 18)", NO co-author
trailer. Staged set = exactly the five NEW files (diff --cached
--name-only); untracked inventory recorded, never touched.

## 8. Runner and replica of record

run_golden_c5.py sha 4723b9a32ef08fa9ee68f6da7d89252b150c5feaa6d3b55d069921837ddfe84f (imports run_cd d0e14057... sha-asserted, p2c_compact 4ad9cee0
sha-asserted). Runner-side asserts already green: G-Da-3 (2 units),
transcription (4 units), P-C5g force-off vs up_zero (4 units, max|diff| 0).
Simulators pre-code (before the block): sim_c5_kernel.py (fp64 mirror of
the nine new kernels + composed sequence on dump inputs vs golden JSON),
sim_c5_parser.py (exact token walk), build-wiring audit (extern decls ==
defs across the four module TUs + test; NY/NX/NZ via -D only; no includes
in module TUs), copy-mapping audit (e): every cudaMemcpy states its mapping.
