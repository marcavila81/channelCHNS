# pin_c7 — CH->NS capillary coupling, force-on (frozen pre-code)

Status: FROZEN before mod_fc.cu / test_c7_fc.cu are written. Canvas sec 20 is
the derivation; this pin is the contract of record for the C7 stage. The
STRUCT gate is defined from MEASURED sim bits (sim_c7_kernel.py, K0 FX BIT
AUDIT), so pin v1 is sim-consistent at freeze (no amendments expected; any
change after freeze = numbered amendment).

## 1. Scope (register row C7, canvas sec 20.1)

The CH->NS capillary coupling of the composed map at single k: Phi generation
(d2ct via the C3-certified D2k route, Dmu = fp2*ct - CN2*d2ct, Phi =
ct*mu0h + c0*Dmu), F' generation (Fx = ((-UP)*1j)*K * Phi left-assoc, Phiy =
d1_apply(Phi) via the C3-certified D1 route, Fy = (-UP)*Phiy), and the
FORCE-ON activation of the certified force-off consumers: fqscale_k/divfr_k
into b (quotient-first, fix 3), wall_rows_k with COMPLEX fy0/fyn = Fy[0]/
Fy[NY-1] (upz flag 0, UNWEIGHTED wall arms, fix 4), lhmv3_k velocity arms via
badd_wz_k. The CH substep (nc_k..cn1) re-runs UNCHANGED on the same inputs
(force-arm invariance: it does not read Fx/Fy). THREE new kernels
(phi_k, fx_k, fy_k); everything else certified, fed non-zero F for the first
time.

## 2. Conventions of record

1. LAYOUT: UNIFORM slot rule everywhere (pin_c3 amendment 3) EXCEPT LH1P/
   RH1P (PACKED-EDGE, the C1-certified PQ_solve_k sole-consumer feed, j0LH/
   j0RH mapping). D-route factors LU1G (3-slot) and LU2G (5-slot) are DUMPED
   and UPLOADED directly; the device RE-FACTORS them from the pristine bands
   on copies (lu_factor3_k on LH1U; 3->5-slot expansion of LH2U then
   lu_factor5_k - the C5 G-C5i/G-C5j certified pattern) and the gates
   G-C7p/G-C7q re-certify the factors vs the dump. LUTH/LUCH/LUV are
   uploaded from the dump (the assemblies are C6/C5-certified; no re-gate).
2. UP IS A GLOBAL HEADER REAL: UP = 0.75*sqrt(2.0)/(Cn*WE) with WE = 20.0
   (run_cd line 44), dumped as a w1 double, passed to fx_k/fy_k as a kernel
   arg. It is NOT a per-unit quantity (state-independent).
3. COUPLING ORDER (verbatim runner): d2ct = d2_apply(ct); d2ct -= K2*ct
   (ONE ksub); Dmu = fp2*ct - CN2*d2ct; Phi = ct*mu0h + c0*Dmu;
   Fx = ((-UP)*1j)*K * Phi (LEFT-ASSOC: ((-UP)*1j) first, then *K, then the
   full complex product with Phi); Phiy = d1_apply(Phi); Fy = (-UP)*Phiy.
   The coupling does NOT modify ct/ut/vt (fresh outputs); the CH substep
   consumes the same ct the coupling consumed.
4. FORCE-ON CONSUMERS (all C5-certified, first non-zero feed): fqscale_k
   (complex*float literal), divfr_k (adds (1j*K)*fqx + dfqy to b), 
   wall_rows_k with upz=0 and fy0/fyn = the DEVICE Fy ends (read back after
   fy_k; the device chain is closed under its own outputs), pack_rhs2_k,
   PQ_solve_k route (k>0), pnscatter_k, scale_dt_k, busub_k, bsub_k,
   badd_wz_k, lhmv3_k (lh2_mv) velocity arms, solve5_k (LUv). The G-Da-2
   decoupling regression (runner-side, exact 0.0 both channels for
   R.make_step AND the runner transcription) certifies that force-off ==
   the independent replicas; force-on differs from force-off ONLY by these
   certified consumers receiving the device-generated F.
5. k=0 STRUCT GATE G-C7n (measured definition): at k=0, FX VALUE exactly
   0.0 at every row (the 1j*0 coefficient kills the value; -0.0==0.0
   compares true) AND FX BITS bit-equal to the dump golden. MEASURED pattern
   (sim K0 FX BIT AUDIT on both k=0 units): FX is NOT all +0.0 bits - 129
   (bulk) / 132 (attached) nonzero-bit rows in exactly two classes,
   (+0.0,-0.0) and (-0.0,+0.0) (the cprod of the (+0.0,-0.0)-class
   coefficient with Phi's signs). NOT claimed identically zero-bit. FY at
   k=0 is genuinely NON-ZERO (all 257 rows nonzero-bit): the wall arms
   receive real force at k=0 - new territory vs C5/C6 (zero-fed).
6. NO ksub REUSE beyond the two certified D2k sites (d2ct, d2khy); NO new
   pack layouts; NO new wall-row semantics (wall_rows_k complex fy0/fyn
   already in the certified signature).
7. commc FEED: bsrc_k indexes commc[i] as an NY-CONTIGUOUS array (the C5
   layout; cudaMemcpy direct, NOT a column) - the copy-mapping audit item.

## 3. Kernel map (mod_fc.cu NEW = phi_k, fx_k, fy_k; (k,i)-grid, h =
i*NX*NZ + k, blk(1,NY)/grid(1,1) in the test = k=0 column; C8 reuses at
full width)

| run_cd line (verbatim source)          | device kernel            | notes |
|----------------------------------------|--------------------------|-------|
| d2ct = d2_apply(ct); d2ct -= K2*ct     | rhmv5_k + solve5_k + ksub_k (C3) | RH2U then LU2f |
| Phi = ct*mu0h + c0*(fp2*ct - CN2*d2ct) | phi_k (NEW)              | float*complex literals; complex*float for ct*mu0h |
| Fx = (-UP * 1j * K) * Phi              | fx_k (NEW)               | c1 = (-UP,0)*(0,1); c2 = c1*K; cprod(c2,Phi) |
| Phiy = d1_apply(Phi)                   | rhmv5_k + solve3_k (C3)  | RH1U then LU1f |
| Fy = -UP * Phiy                        | fy_k (NEW)               | float*complex literal |
| fqx/fqy = F*rhoinv                     | fqscale_k (C5)           | first non-zero feed |
| divFr = 1j*K*fqx + D1(fqy); b += divFr | divfr_k (C5) + D1 route  | |
| d0 += Fy[0]; d1_ += Fy[NY-1]           | wall_rows_k (C2)         | upz=0, COMPLEX fy0/fyn |
| bu += lh2_mv(Fx); bv += lh2_mv(Fy)     | lhmv3_k + badd_wz_k (C5) | walls forced +0.0 |
| un/vn = LUv^-1 (bu/bv)                 | solve5_k (C3)            | vn slaved at k=0 |

Reused certified kernels, NO re-gate of the C6/C5 chains beyond the listed
gates. New kernels: phi_k, fx_k, fy_k (THREE, mod_fc.cu).

## 4. Dump layout (c7_golden_dump.txt, sha
92b2364c44dca2ec7b1f0fe6f287c5ac444952c758cdae2b2f40d19c8045e315, 1615900 B)

AMENDMENT 1 (2026-12-23, with VER C7 GIT+GATE v2): the v1 list below omitted
MUT and misplaced MV/LUV (it described the v1 test's erroneous parse walk,
which desynced every per-unit gate from row 0 and FATALed at unit 2 - the
run defect of record, v1 commit 070b8e6). The list below is the WRITER's
order of record (run_golden_c7.py, verified against the dump's BEGIN/END
sequence and mechanized as parse_order_check.py: fixed test CLEAN 61 tags,
v1 defect state DIRTY at exactly MUT/MU0H, certified C5 test CLEAN 31 tags,
certified C6 test CLEAN 35 tags).

GLOBAL: NY; header UP, CN2, FAC_TH0, F1_TH, FAC_CH0; sections Y, LH1U, RH1U,
LH2U, RH2U, LH1P, RH1P, LU1G, LU2G. Per unit: K, K2, MUW0, MUW1, KAPUV,
MINPIV, KAPTH, MINTH, KAPCH, MINCH (header); RHO, RHOINV, MUT, MU0H, FP2,
C0, DC0, CH_C, MV, LUV, MTH, MCH, LUTH, LUCH (reals); COMMC, HT, HY, CT,
UT, VT, C, CM, PHI, FX, FY, NC, RC, R1, TH, R2, CN1, UN, VN (complex NY) +
RHS2, PQY2 (complex 2NY). Two token pairs per complex boundary. Golden JSON:
golden_c7_fc.json (sha 5f4d87a88172d04f9d1a027268884e04354df88fdcfbe86e20d5a
9834b16acf4). MUT is dumped for completeness (the Mv assembly is C5-certified;
no re-gate).

## 5. Units and states

bulk_k10000, attached_k10000, bulk_k0_pin, attached_k0_pin (same 4 units and
seed-41 states as C5/C6; states config-independent). Runner-observed:
kap_uv 17815760.16 (bulk) / 10021155.42 (attached) - G-Da-3 anchored;
|Phi| ~ 8.134e+04 (bulk) / 2.300e+03 (attached); |Fx| ~ 1.725e+07 / 4.879e+05
at k=100; FX value-zero at k=0 (convention 5); |un| ~ 2.428e+03 (bulk, k=100)
vs 5.689e-02 (bulk, k=0). The k=100 force-on response is ~4 decades above
the k=0 slaved response - the coupling is the dominant u-channel term at
k=100 for this state.

## 6. Gates (58) and predictions

GLOBAL (2): G-C7p LU1 bits, G-C7q LU2 bits (device re-factors vs dumped
LU1G/LU2G; C5 G-C5i/G-C5j re-certification on the C7 dump). Per unit (13):
G-C7a PHI bits, G-C7b FX bits, G-C7c FY bits, G-C7d NC bits, G-C7e RC bits,
G-C7f R1 bits, G-C7g TH bits, G-C7h R2 bits, G-C7i CN1 bits, G-C7j RHS2
bits, G-C7k PQY2 bits (all 4 units; k=0 vs slaved zeros), G-C7l UN bits,
G-C7m VN bits = 52. G-C7n STRUCT k0 (convention 5) on the two k=0 units = 2.
TOTAL 58.
PREDICTIONS (pre-registered): P-C7a first build NVCC_RC=0, 58/0, EXIT 0;
P-C7b G-C7n structural passes on both k=0 units (FX value-zero + measured
bit pattern device-side); P-C7c zero first-mismatch diagnostics; P-C7d
warnings in the scanf unused-result class only (no new classes from
mod_fc.cu); P-C7e the coupling gates (G-C7a/G-C7b/G-C7c) pass bit-exact on
all 4 units (the NEW kernels, new data vs C6); P-C7f the force-on consumer
gates (G-C7j RHS2, G-C7l UN, G-C7m VN) pass bit-exact on all 4 units (the
C5-certified consumers' first non-zero feed - NEW data, same op order).
FAIL-only first-mismatch diagnostics (cmp2col/cmp2vec pattern) throughout.
STOP on: any sha/byte mismatch, any security hit, control failure, origin
mismatch, ANY tracked modification outside the staged set, a certified module
sha != its recorded value, NVCC_RC != 0, any gate FAIL, push failure.

## 7. Ship plan (LAYOUT-FROM-TREE: C1/C2/C3/C5/C6 precedent)

NEW files only, five transports: code/src/mod_fc.cu, code/src/test_c7_fc.cu,
validation/scheme_s_c7/pin_c7.md, validation/scheme_s_c7/c7_stage_shas.txt,
validation/scheme_s_c7/c7_golden_dump.txt. Cluster mkdir -p
validation/scheme_s_c7. NEVER re-ship mod_deriv3.cu / mod_wall.cu /
mod_pq.cu / mod_nsvel.cu / mod_ch.cu (committed at the C6 tip 5d85e8f...);
NEVER copy head.h; build in code/src with -I.
BUILD: nvcc -fmad=false -O2 -DNY=257 -DNX=256 -DNZ=129 test_c7_fc.cu
mod_fc.cu mod_ch.cu mod_nsvel.cu mod_deriv3.cu mod_wall.cu mod_pq.cu -o
test_c7_fc -I. -arch=sm_<cap> - SEVEN TUs (test + six modules): mod_nsvel
BACK IN (bsrc/fqscale/divfr/pack_rhs2/pnscatter/scale_dt/busub/bsub/
badd_wz), and mod_ch STAYS IN (the C7 CH-chain gates launch the certified
nc_k/rc_k/wz_rows_k; LUTH/LUCH themselves are dump-uploaded, but the
consumers are mod_ch kernels).
Expected origin/scheme-s tip before block: 5d85e8fa8c3968969a6fa2e6ff4e48b49
15506ff. Commit message: "C7: CH->NS capillary coupling force-on - Phi/F'
generation + certified consumers (canvas sec 20)", NO co-author trailer.
Staged set = exactly the five NEW files.

## 8. Runner and replica of record

run_golden_c7.py sha debe20c0bfdca808517aaf63f84a154e732bcead325411507281a981cba00447
(imports run_cd d0e14057... asserted, p2c_compact 4ad9cee0... asserted,
golden_c5_nsv.json 4220d89c... asserted, golden_c6_ch.json a152a9c2...
asserted, golden_c3_deriv.json 6c4d014a... asserted). Runner-side asserts
green: G-Da-3 (2), transcription (4), C6 bit-equal (4 units x NC/RC/R1/TH/
R2/CN1/CT/UT/VT/C/CM + bands), C5 bit-equal (4 units x MV/LUV/kap/minpiv/
COMMC/HT/HY), P-C5g re-run with the real coupling block (4), ct vs C3
golden (3 + config-independence), G-Da-2 decoupling regression re-run BOTH
via R.make_step AND the runner transcription (exact 0.0 both channels).
sim_c7_kernel.py 7fafd187b47b365035af1f69cccf6a6b238e0bd0c9c98c81556093573138e71b:
ALL 52 gate-equivalents BIT-EXACT on dump inputs only + the K0 FX BIT AUDIT
(129/132 nonzero-bit rows, two +/-0 classes; FY genuinely non-zero).
decl_order_check.py on test_c7_fc.cu: CLEAN (124 statements, 0 problems).
