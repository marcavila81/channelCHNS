# pin_c6 — CH two-stage device chain (frozen pre-code)

Status: FROZEN before mod_ch.cu / test_c6_ch.cu are written. Canvas sec 19 is
the derivation; this pin is the contract of record for the C6 stage. The
STRUCT gate is defined from MEASURED sim bits (sim_c6_kernel.py 77f0c394,
K0 BIT AUDIT), so pin v1 is sim-consistent at freeze (no amendments expected;
any change after freeze = numbered amendment).

## 1. Scope (register row C6, canvas sec 19.1)

The CH substep of the composed map at single k: predictor states ct/ut/vt,
N_c assembly, the two-stage Helmholtz pair r1 = lh2_mv(Rc) with walls zeroed,
th = LUth^-1 r1, r2 = lh2_mv(th) with walls zeroed, cn1 = LUch^-1 r2, on the
k-dependent ch_bands (M_th, M_ch, FD wall rows, banded no-pivot). NO PQ
consumer in this stage: the dump has NO PACKED sections (uniform layout
everywhere). Force-arm invariance: Nc/Rc/th/cn1 do not read Fx/Fy; C7
activates force without touching this chain (only ct changes with the state,
and ct is force-independent). Phi/F' generation is C7 content.

## 2. Conventions of record

1. LAYOUT: UNIFORM slot rule everywhere (pin_c3 amendment 3). LH2U 3-slot,
   RH2U 5-slot; MTH/MCH/LUTH/LUCH 5-slot.
2. WALL ROWS OF M_th/M_ch: the certified ch_bands semantics, verbatim: dense
   row 0 = [FD0..FD4, 0...], dense row NY-1 = [0..., FD5..FD9]; the UNIFORM
   serialization band-projects row 0 to slots [0, 0, FD0, FD1, FD2] (FD3,
   FD4 drop out of row 0's 5-band) and row NY-1 to slots
   [FD7, FD8, FD9, 0, 0] (FD5, FD6 drop out). The device assembly kernels
   overwrite the general-band entries of rows 0/NY-1 with exactly those
   projected values. FD itself is y-geometry: fd_wall_rows(y), certified
   equal to the device wall_rows_k FDout (sim cross-check PASS).
3. k=0 CHAIN: v/vm slaved to [0j] BEFORE the predictors (verbatim), so
   vt = [2*0 - 0] = [+0.0j] vector; the CH substep otherwise runs IN FULL at
   k=0 (no branch skips): Nc is COMPUTED (1j*0*c0*ut + dc0*vt) and its bits
   are a +/-0 pattern, NOT identically +0.0 (measured: 13/9 nonzero-bit rows
   in the two k=0 units); r1/r2 wall zeroing, th, cn1 all run.
4. STRUCT GATE G-C6m (measured definition): at k=0, VT all +0.0 bits
   (device-side verification of the input slaving) AND NC bit-equal to the
   dump golden (the +/-0 pattern pinned bitwise; not claimed identically
   zero).
5. INPUTS: CT, UT, VT, C, CM, HT are per-unit dump sections (complex);
   C0, DC0, CH_C per-unit real sections; K, K2, MUW0, MUW1, KAPTH, MINTH,
   KAPCH, MINCH header. FAC_TH0, F1_TH, FAC_CH0 are GLOBAL header reals
   (module constants of run_cd, dumped as w1 doubles; the device gets them
   as kernel args).
6. CROSS-CHECKS of record (runner-side, green pre-dump): ct BIT-EQUAL to the
   certified C3 golden for the three shared units + config-independence for
   attached_k0_pin; Mth/Mch/LUth/LUch/ka/minpiv BIT-EQUAL to R.ch_bands' own
   output on all 4 units (the CH-band kappas have NO external anchor — the
   transcription check is the check of record).
7. b2-substitution discipline: NO ksub reuse anywhere in this stage (no k^2
   subtractions outside the band coefficients); wz_rows_k is a NEW kernel
   (assignment (+0.0,+0.0) of rows 0/NY-1 — NOT the badd_wz add-then-zero
   pattern; r1/r2 are fresh lh2_mv outputs).

## 3. Kernel map (mod_ch.cu, NEW; (k,i)-grid, h = i*NX*NZ + k, blk(1,NY)/
grid(1,1) in the C6 test = k=0 column; C8 reuses at full width)

| run_cd line (verbatim source)        | device kernel        | notes |
|--------------------------------------|----------------------|-------|
| Mth assembly + FD wall rows          | assemth_k <<<1,1>>>  | tth = fac0 - f1*K2 host double; M = tth*LH2slot + f1*RH2slot; rows 0/NY-1 = projected FD rows (convention 2) |
| Mch assembly + FD wall rows          | assemch_k <<<1,1>>>  | tch = fac_ch0 - K2; M = tch*LH2slot + rv (NO 1.0* coefficient); same wall rows |
| LUth/LUch = band_factor(2,2)         | lu_factor5_k (C3)    | in place on COPIES of MTH/MCH; G-C6b/G-C6d |
| Nc = 1j*K*c0*ut + dc0*vt             | nc_k                 | LITERAL (1j*K) first, then c0, then ut; plus cprod((dc0,0), vt); left-assoc |
| Rc = (4c - cm)/(3DT) + ch_c*ct - Nc  | rc_k                 | cprod((4,0),c), csub cm, cquot(.,(3DT,0)), cadd cprod((ch_c,0),ct), csub Nc; 3DT host double |
| r1 = lh2_mv(Rc); r1[0]=r1[NY-1]=0j   | lhmv3_k (C3) + wz_rows_k | LH2 uniform |
| th = band_solve(LUth, r1)            | solve5_k (C3)        | |
| r2 = lh2_mv(th); walls zeroed        | lhmv3_k (C3) + wz_rows_k | |
| cn1 = band_solve(LUch, r2)           | solve5_k (C3)        | |
| FD (device route)                    | wall_rows_k (C2)     | called ONCE globally: FDout is y-geometry only; htw gathered from unit 0's HT, muw from unit 0's header; dout/tdbg ignored |

Reused certified kernels, NO re-gate: lu_factor5_k, lhmv3_k, solve5_k
(mod_deriv3.cu d03361f2...), wall_rows_k (mod_wall.cu a06f9e13...).
New kernels: assemth_k, assemch_k, nc_k, rc_k, wz_rows_k (FIVE, mod_ch.cu).

## 4. Dump layout (c6_golden_dump.txt, sha
66164036802925350b6aba8aef99c8eaf68cc5e89d612d12ac2f1d8fbfe9974d, 862915 B)

GLOBAL: NY; header FAC_TH0, F1_TH, FAC_CH0; sections Y, LH2U, RH2U. Per
unit: K, K2, MUW0, MUW1, KAPTH, MINTH, KAPCH, MINCH (header); C0, DC0, CH_C,
MTH, MCH, LUTH, LUCH (reals); CT, UT, VT, C, CM, HT, NC, RC, R1, TH, R2, CN1
(complex). Two token pairs per complex boundary. Golden JSON:
golden_c6_ch.json (sha a152a9c2b8a5fe6f54703752f24353a0932d081379d1e9481ec65132820307aa).

## 5. Units and states

bulk_k10000, attached_k10000, bulk_k0_pin, attached_k0_pin (same 4 units and
seed-41 states as C5; states config-independent). Runner-observed kappas:
ka_th 51060.58754 (k=100) / 55977.10479 (k=0), ka_ch 2953995.401 / 2990731.742
— config-INDEPENDENT (Mth/Mch depend on k2 + FD + the global bands only);
bit values in the dump.

## 6. Gates (50) and predictions

Per unit (12): G-C6a MTH bits, G-C6b LUTH bits, G-C6c MCH bits, G-C6d LUCH
bits, G-C6e KAPTHMIN bits (host recompute from the device factors, C1
G-C1b pattern), G-C6f KAPCHMIN bits, G-C6g NC bits, G-C6h RC bits, G-C6i R1
bits (post-wall-zero), G-C6j TH bits, G-C6k R2 bits (post-wall-zero), G-C6l
CN1 bits = 48. G-C6m STRUCT k0 (convention 4) on the two k=0 units = 2.
TOTAL 50.
PREDICTIONS (pre-registered): P-C6a first build NVCC_RC=0, 50/0, EXIT 0;
P-C6b G-C6m structural passes on both k=0 units (VT all +0.0 bits device-
side); P-C6c zero first-mismatch diagnostics; P-C6d warnings in the scanf
unused-result class only (no new classes from mod_ch.cu); P-C6e the CH-band
factor gates (G-C6b/G-C6d) pass bit-exact on all 4 units (the k-dependent
band assembly + factor path, new data vs C3). FAIL-only first-mismatch
diagnostics (cmp2col/cmp2vec pattern) throughout.
STOP on: any sha/byte mismatch, any security hit, control failure, origin
mismatch, ANY tracked modification outside the staged set, a certified module
sha != its recorded value, NVCC_RC != 0, any gate FAIL, push failure.

## 7. Ship plan (LAYOUT-FROM-TREE: C1/C2/C3/C5 precedent)

NEW files only, five transports: code/src/mod_ch.cu, code/src/test_c6_ch.cu,
validation/scheme_s_c6/pin_c6.md, validation/scheme_s_c6/c6_stage_shas.txt,
validation/scheme_s_c6/c6_golden_dump.txt. Cluster mkdir -p
validation/scheme_s_c6. NEVER re-ship mod_deriv3.cu / mod_wall.cu /
mod_pq.cu / mod_nsvel.cu (committed at the C5 tip 59e6eaf...); NEVER copy
head.h; build in code/src with -I.
BUILD: nvcc -fmad=false -O2 -DNY=257 -DNX=256 -DNZ=129 test_c6_ch.cu
mod_ch.cu mod_deriv3.cu mod_wall.cu mod_pq.cu mod_nsvel.cu -o test_c6_ch -I.
-arch=sm_<cap> — FIVE module TUs (mod_nsvel.cu linked but unused by the C6
test? NO: test_c6_ch.cu does not call mod_nsvel kernels; mod_nsvel.cu is NOT
in the build. The frozen command is the FOUR-TU line: test_c6_ch.cu
mod_ch.cu mod_deriv3.cu mod_wall.cu mod_pq.cu). Expected origin/scheme-s tip
before block: 59e6eafb08711d85f1b8e26b7e4ce6f828ff2b29. Commit message:
"C6: CH two-stage - M_th/M_ch bands + Helmholtz pair (canvas sec 19)", NO
co-author trailer. Staged set = exactly the five NEW files.

## 8. Runner and replica of record

run_golden_c6.py sha 9aa289112d06ed7827c9f5f700de4fff6149623c3ce735d8c55c1c16bf507cf6
(imports run_cd d0e14057... asserted, p2c_compact 4ad9cee0... asserted,
golden_c3_deriv.json 6c4d014a... asserted). Runner-side asserts green:
ch_bands transcription (4 units x Mth/Mch/LUth/LUch/ka/minpiv), ct vs C3
golden (3 units bit-exact + config-independence), fd_wall_rows(y dump) ==
module FD global (sim). sim_c6_kernel.py 77f0c39428437c013373a9f62aa00dfdbe
ee9466f0fbac15ddb366bf15b35578: ALL 48 gate-equivalents BIT-EXACT on dump
inputs only + the K0 BIT AUDIT (VT clean, NC +/-0 pattern 13/9 rows).
sim_c6_parser.py + wiring/copy-mapping audits: pre-block, this round.
