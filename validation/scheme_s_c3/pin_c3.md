# pin_c3.md — CUDA C3: the deriv/Helmholtz pairs as standalone applies (D¹, D²_k, LH-premultiplied rhs). FROZEN pre-code. 2026-12-22 night.

Derivation of record: canvas §17 (v1). Code audit of record: canvas §17.2/§17.3 —
production HAS the pair assembly (get_CD_dev1/2, A2-certified) and the premultipliers
(mul_LH_k L569 / mul_RH_k L621, op order verified == lh1_mv/rh1_mv/rh2_mv bit-for-bit
for the ascending-column accumulation and the CPython complex_mul decomposition);
production does NOT have the standalone derivative applies (its fused LU_x/pg/v/th/ch_k
solves are hard-wired implicit-viscous combinations with Dirichlet walls). C3's new
content = the applies, as standalone kernels, mirroring the C1 re-scope pattern.

## Frozen config (registered, NOT re-gridded — anchor values of the certified chain)

NY=257 (head.h default; the certified NY), NX=256, NZ=129; the certified y-grid,
LH1/RH1/LH2/RH2 dense rows, LU_LH1/LU_LH2 factors, base_fields, d1_apply/d2_apply,
lh1_mv/lh2_mv, nrmz all imported DIRECTLY from run_cd.py (chain of record d0e14057…,
sha-asserted at runner start) + p2c_compact.py (frozen 4ad9cee0…, sha-asserted).
No re-transcription where an import exists.

## Units (3, from the certified C-D machinery, deterministic seed 41 — the C-D certified state pattern)

  U1 (bulk, 100)   U2 (attached, 100)   U3 (bulk, 0)
state = the C-D power-iteration seed (random.seed(41), uniform(−.5,.5) complex per
component, normalized — run_cd verbatim); ct = 2c − c⁻ (c = rows 0..NY−1, c⁻ = rows
4NY..5NY−1); per unit, via the certified map lines ONLY: d2ct = d2_apply(ct); D²_k(ct)
= d2ct − K2·ct (K2 = float(k)·float(k)); Dmu = fp2·ct − CN2·d2ct_k; Phi = ct·mu0h +
c0·Dmu; golden vectors = R.d2_apply(ct) (pure), D²_k(ct), R.d1_apply(Phi), R.lh1_mv(Phi),
R.lh2_mv(Phi) — all module functions, zero transcription. Cross-check of record
(runner assertion, pre-registered P-C3f): the runner recomputes d0/d1 exactly as
run_golden_c2.py did and asserts bit-equality against golden_c2_wall.json
(8fa43397…, sha-asserted) for the three shared units (U1/U2/U3 there = bulk/attached
k=100 and bulk k=0, up_zero=False) — the C3 golden ct/Phi ARE the certified C2 chain's
intermediate values.

## Dump (kernel-input contract; the device derives NOTHING from the grid)

GLOBAL: NY; LH1 (3·NY), RH1 (5·NY), LH2 (3·NY — production's LH_2 device array is
3-slot, same as LH_1), RH2 (5·NY), LU1G (3·NY from R.LU_LH1), LU2G (5·NY from
R.LU_LH2 — the generic ml=2 factorization of the 3-band LH2: its out-of-band slots are
provably +0.0 after the factorization and its slot-0 entries are the stored ±0 zero
multipliers the generic solve reads back, so the 5-slot layout carries the full state).
AMENDMENT 2 (same session, pre-code): LH2 rides 3-slot (the dumped 5-slot draft made
the lh2_mv gate read a 3-slot stride off a 5-slot array — sim catch, 3 gates FAIL);
the test expands the dumped 3-slot LH2 into the 5-slot factor input by PURE INDEX
SHIFT (5-slot slot s = 3-slot slot s−1 for s=1..3, exact 0.0 fill at s=0,4 — data
movement only, no arithmetic, so nothing is derived).
LAYOUT (amendments 1-3 of record, all pre-code, all caught by sim_c3_kernel on the
golden builds — the dry-audit working as designed; no cluster cost): the draft
uniform rule was first contradicted by the production read pattern (15/18 sim gates
FAIL), the production packed-edge layout (get_CD_dev j0(i) = max(0,i−ml) +
min(NY−1,i+ml) − i − ml, slots = dense[i][j0+s]) was then adopted but its
row-dependent top/bottom edge shifts made the 3→5-slot LH2 expansion ill-defined
(singular-col catch). LAYOUT OF RECORD (amendment 3): UNIFORM slot rule, slot s of
row i = dense[i][i−ml+s], 0.0 out of range; LH1/LH2 3-slot (production's LH_1/LH_2
arrays are 3-slot), RH1/RH2 5-slot, LU1G 3-slot, LU2G 5-slot (the factor view of the
3-band LH2: out-of-band slots provably +0.0, slot-0 entries = the stored ±0 zero
multipliers the generic solve reads back); the test expands the dumped 3-slot LH2
into the 5-slot factor input by PURE UNIFORM INDEX SHIFT (5-slot slot s = 3-slot
slot s−1, exact 0.0 at s=0,4 — data movement only). Justification of record: the
slot map is a STORAGE convention with no semantic content; the certified properties
are the dense operation sequence — ascending-column accumulation, the band_factor
m!=0 guard, the clamped +0.0 out-of-band reads (every update touching an
out-of-band dense entry is −m·(+0.0), so out-of-storage clamp reads are exact), and
the CPython complex_mul / _Py_c_quot decompositions — all preserved under the
uniform rule, and the mv kernels' op order is IDENTICAL to mul_LH_k/mul_RH_k's
(their au = i−ml+j−jright+jleft = j0+j mapping touches the same (coefficient,
column) pairs in the same order; recorded analytically in canvas §17.3).
UNITS (3): name; K; K2; CT (NY complex, 2 hex doubles each); PHI; D2G (golden D²_k(ct));
D2PURE (golden R.d2_apply(ct)); D1G (golden R.d1_apply(Phi)); LH1G (golden R.lh1_mv(Phi));
LH2G (golden R.lh2_mv(Phi)). Every BEGIN/END boundary = TWO token pairs (C1 v3 lesson).
Transport: gzip -n −9 + base64 −w 76, sha-gated both ends; the dump goes by SSH stdin
(precedented, C1/C2 adjudicated benign — the cluster sha gate is the authority).

## Gates (18; bit-exact class, no tolerance bands)

Global (2): G-C3a LU1 bits (device factor of the dumped LH1 band vs LU1G);
G-C3b LU2 bits (device factor of the dumped LH2 band vs LU2G).
Per unit (15): G-C3c D²_k(ct) bits (device: RH2·f → 5-slot no-pivot solve → −K2·f vs
D2G); G-C3d D²PURE bits (device pre-subtraction solve output vs D2PURE);
G-C3e D¹(Phi) bits (device: RH1·Phi → 3-slot solve vs D1G); G-C3f lh1_mv(Phi) bits;
G-C3g lh2_mv(Phi) bits.
Structural (1, U3): G-C3h k=0 annihilation: the post-K2 output is bit-equal to D2PURE
(the K2·f term contributes exactly ±0.0 and the d2 components are nonzero — the C2
G-C2d pattern).

## Pre-registered predictions (findings; falsified = recorded, never tolerance-widened)

P-C3a: 18/0 first build. P-C3b: LU bits exact on first build (the slot-generic
transcription of band_factor is deterministic; the m==0 guard and the +0.0
out-of-band identities are exact). P-C3c: D¹/D²_k/lh-mv vectors bit-exact on all
units (the kernels replicate the certified op sequences on identical values — the
CPython complex_mul / _Py_c_quot decompositions are mirrored verbatim in-kernel).
P-C3d: the G-C3h annihilation is bit-exact (the d2 components are generic random
sums, never ±0). P-C3e: the FOUR-part dry-audit (build wiring; stream plumbing
token-walk; kernel-semantics bit-exact sim vs golden json; gate-comparison review)
clean BEFORE any cluster build. P-C3f: the runner's d0/d1 cross-check against
golden_c2_wall.json is bit-exact on the three shared units.

## Build (template; final -arch from the card's compute_cap; two-TU + -D convention from C1/C2)

nvcc -fmad=false -O2 -DNY=257 -DNX=256 -DNZ=129 test_c3_deriv.cu mod_deriv3.cu -o test_c3_deriv -I. -arch=sm_<cap>

## Discipline

Derivation BEFORE runner (canvas §17); pin frozen BEFORE code (this file); golden
values Python-side BEFORE any cluster build; dump carries kernel inputs (device
derives nothing); simulators (kernel + parser) bit-exact pre-cluster; FAIL feeds
diagnosis/amendment BEFORE the certificate (a bit-exact gate has no tolerance to
widen); one-paste block per the relay-minimization protocol (git included, Code-side,
cluster-node named, CUDA env-export step standard, most-free card rule ≥8000 MiB).
