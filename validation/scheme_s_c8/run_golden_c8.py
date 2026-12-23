#!/usr/bin/env python3
"""run_golden_c8 — C8 full-width composed-step mirror (pin_c8.md conventions, v4).

v4 (post-STOP fix round, 2026-12-23; C8 v1 STOPPED at STEP 7 on the
  regenerated-dump determinism gate): NUMERIC BACKEND OF RECORD asserted at
  import. The certified mirror semantics (C1-C7 bit-exactness, dump of record
  a1df1a49...) are defined on the ARCHIVED NUMPY SHIM (pure-Python fp64,
  sequential summation); under real numpy the banded LU's @ reductions
  dispatch to BLAS-class kernels with a different summation order -> ULP-level
  differences entering at the long-reduction wall rows (measured cluster-side:
  regen dump 45bb79a7..., Y and inputs identical, 276 single-line hunks). v4
  asserts BOTH that the shim file next to this runner is the archived shim AND
  that the imported numpy module IS that shim; any other backend FATALs before
  any computation. No numeric-path change of any kind vs v3.
v3 (pre-ship fix round, 2026-12-23; no code existed against the v2 dump):
  - dump channel tags UPPERCASE (C7 grammar; parse_order_check.py walks test
    parse comments as [A-Z][A-Z0-9_]* only, so v2's IN_c-style tags were
    unwritable in any test's parse walk -> DIRTY by construction);
  - trace mislabel fixed: v2 trace['HT'] carried hy; v3 traces HT=ht, HY=hy;
  - PQY2 rides the dump (pin G-C8e names the C7 stage set incl. PQY2; v2's
    trace dropped y2);
  - MINPIV/PQPATH as BEGIN/END sections; GLOBAL/CTRLUNITS markers as
    BEGIN/END (C7 format, per pin_c8 section 2.8 "text in the C7 format").
v2 2ccdda89 refers to pin_c8.md; the v2 RUNNER sha 41a5c820... is superseded.

Golden side of the C8 gate: the certified map (run_cd's primitives, embedded
via the frozen run_cd module) instanced per spectral mode by the PRODUCTION
mode rule, with make_step PARAMETERIZED as (cfg, K, K2).

Controls (all must pass before any production instancing):
  CTRL-1  mirror-vs-run_cd: parameterized make_step at (K=k, K2=k*k) reproduces
          run_cd.make_step(cfg, k) BIT-EXACTLY (end states) on the four
          certified units, hash sentinel states.
  CTRL-2  fp32 input-quantization arm (measurement only): probe inputs
          double->float32->double, rerun, max rel dev per channel reported.

Modes:
  --mode subset (default) : controls + probe dump (text, C7 discipline)
  --mode full             : + all 33024 modes x 2 configs, binary goldens
                            c8_golden.bin + c8_mode_table.bin + kx=0 audit

v5 fix (v4 STOP at STEP 8, adjudicated): c8_mode_table.bin is accumulated
  ONCE (records are config-independent; test gate NMODE*6*8); v4 wrote it
  once per config pass (66,048 records = 3,170,304 B). The KX0 audit prints
  its true row denominator. Numeric path UNCHANGED.
"""
import os, sys, json, hashlib, struct, argparse, time

DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(DIR)
sys.path.insert(0, DIR)

SHA_MODULE = hashlib.sha256(open('p2c_compact.py', 'rb').read()).hexdigest()
EXP_MODULE = '4ad9cee0086220865c93800432e500826c73b572bf99a0b62713f9dc7569be80'
assert SHA_MODULE == EXP_MODULE, 'FROZEN MODULE CHANGED: %s' % SHA_MODULE

SHA_RUNCD = hashlib.sha256(open('run_cd.py', 'rb').read()).hexdigest()
EXP_RUNCD = 'd0e140570a14e96ae3d01862910812b59939be9ed8ddf931411d03e0e4ae606e'
assert SHA_RUNCD == EXP_RUNCD, 'FROZEN RUNNER CHANGED: %s' % SHA_RUNCD

SHA_SHIM = hashlib.sha256(open('numpy.py', 'rb').read()).hexdigest()
EXP_SHIM = '552fcd66a32737e714d7b9ce8f20f09409271d4dbd77dc8709b78eb4ada58687'
assert SHA_SHIM == EXP_SHIM, 'FROZEN SHIM CHANGED: %s' % SHA_SHIM

import numpy as np  # CERTIFIED BACKEND OF RECORD (v4): the archived shim, asserted below
EXP_NPFILE = os.path.realpath(os.path.join(DIR, 'numpy.py'))
assert os.path.realpath(np.__file__) == EXP_NPFILE, \
    'UNCERTIFIED NUMERIC BACKEND: imported numpy from %s; backend of record is the archived shim numpy.py next to this runner' % np.__file__
import run_cd as R  # certified primitives + constants (sha asserted above)

OUT = []
def rep(s):
    OUT.append(s); print(s, flush=True)

NY = R.NY
NX, NZ = 256, 129
NMODE = NX * NZ
NM = (1 << 64) - 1
GOLD = 0x9E3779B97F4A7C15
PI2 = 6.283185307179586
LX = 5.0
LZ = 5.0
CHANS = ['c', 'u', 'v', 'P', 'cm', 'um', 'vm', 'Pm']
# v3: dump TAG grammar is C7-format UPPERCASE (parse_order_check.py normalizes
# test parse-walk comments against [A-Z][A-Z0-9_]* only; v2's lowercase
# channel tags (IN_c...) were unwritable in a test's parse walk -> DIRTY by
# construction. Disclosed pre-ship; no code existed against the v2 dump.)
TAGS = ['C', 'U', 'V', 'P', 'CM', 'UM', 'VM', 'PM']
AMP = [0.10, 0.05, 0.02, 0.05, 0.10, 0.05, 0.02, 0.05]

# ---- pin convention 6: input field of record (EXACT formulas) ----
def _mix64(z):
    z &= NM
    a = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & NM
    b = ((a ^ (a >> 27)) * 0x94D049BB133111EB) & NM
    return b ^ (b >> 31)

def elem(g, m, ch, i):
    """One complex state element; bit-identical to the CUDA generator."""
    x0 = ((m << 40) ^ ((ch + 8 * g) << 32) ^ i) & NM
    s1 = (x0 + GOLD) & NM
    h_re = _mix64(s1)
    s2 = (s1 + GOLD) & NM
    h_im = _mix64(s2)
    # exact three-step order of the pin:
    tre = (h_re >> 11) * 2.0 ** -53
    tre = tre - 0.5
    tre = tre * (2.0 * AMP[ch])
    tim = (h_im >> 11) * 2.0 ** -53
    tim = tim - 0.5
    tim = tim * (2.0 * AMP[ch])
    return complex(tre, tim)

def state_column(g, m):
    """8-channel state x = [c,u,v,P | cm,um,vm,Pm], concatenated."""
    x = []
    for ch in range(8):
        x += [elem(g, m, ch, i) for i in range(NY)]
    return x

# ---- pin convention 1-2: production mode rule ----
def mode_rule(m):
    ix = m // NZ
    if not (ix < NX // 2):
        ix = ix - NX
    iz = m % NZ
    kx = (PI2 / LX) * float(ix)
    kz = (PI2 / LZ) * float(iz)
    K = kx
    K2 = kx * kx + kz * kz
    return ix, iz, kx, kz, K, K2

# ---- parameterized traced make_step (transcription of run_cd lines 235-356;
# signature (cfg, K, K2, up_zero=False, nc_zero=False, j1=False, trace=None);
# CTRL-1 asserts bit-equality vs R.make_step at (K=k, K2=k*k)) ----
def make_step_p(cfg, K, K2, up_zero=False, nc_zero=False, j1=False, trace=None):
    y_int = 0.75 if cfg == 'bulk' else 1.0e-3
    B = R.base_fields(y_int)
    rho, rhoinv, c0, fp2, mu0h, dc0 = B['rho'], B['rhoinv'], B['c0'], \
        B['fp2'], B['mu0h'], B['dc0']
    comm_c, ch_c, mu_eff_w = B['comm_c'], B['ch_c'], B['mu_eff_w']
    LUth, mp_th, ka_th, LUch, mp_ch, ka_ch = R.ch_bands(K2)
    Mv = [[((R.G0 / R.DT) * rho[i] + B['mu_t'][i] * K2) * R.LH2r[i][j]
           - B['mu_t'][i] * R.RH2r[i][j] for j in range(NY)] for i in range(NY)]
    Mv[0] = [1.0 if j == 0 else 0.0 for j in range(NY)]
    Mv[NY - 1] = [1.0 if j == NY - 1 else 0.0 for j in range(NY)]
    LUv = R.band_factor(Mv, NY, 2, 2)
    kv, minpv = R.band_kappa(LUv, NY), min(abs(LUv[i][i]) for i in range(NY))
    Mq = R.build_pq(K2, rhoinv, gauge_pin=(K2 == 0.0))
    sq = R.Solve2F(Mq, 'PQ_%s_K%g_K2%g' % (cfg, K, K2))
    _ = (kv, ka_th, ka_ch, mp_th, mp_ch)

    def step(x):
        c = x[0:NY]; u = x[NY:2 * NY]; v = x[2 * NY:3 * NY]; Pp = x[3 * NY:4 * NY]
        cm = x[4 * NY:5 * NY]; um = x[5 * NY:6 * NY]
        vm = x[6 * NY:7 * NY]; Pm = x[7 * NY:8 * NY]
        if j1:
            cm = c; um = u; vm = v
        if K2 == 0.0:
            v = [0j] * NY
            vm = [0j] * NY
        ct = [2.0 * c[i] - cm[i] for i in range(NY)]
        ut = [2.0 * u[i] - um[i] for i in range(NY)]
        vt = [2.0 * v[i] - vm[i] for i in range(NY)]
        ht = [2.0 * u[i] - 0.5 * um[i] for i in range(NY)]
        hy = [2.0 * v[i] - 0.5 * vm[i] for i in range(NY)]
        if trace is not None:
            trace['CT'] = ct; trace['UT'] = ut; trace['VT'] = vt
            trace['HT'] = ht; trace['HY'] = hy   # v3: v2 mislabeled HT=hy
        d2ct = R.d2_apply(ct)
        d2ct = [d2ct[i] - K2 * ct[i] for i in range(NY)]
        Dmu = [fp2[i] * ct[i] - R.CN2 * d2ct[i] for i in range(NY)]
        Phi = [ct[i] * mu0h[i] + c0[i] * Dmu[i] for i in range(NY)]
        Fx = [(-R.UP * 1j * K) * Phi[i] for i in range(NY)]
        Phiy = R.d1_apply(Phi)
        Fy = [-R.UP * Phiy[i] for i in range(NY)]
        if up_zero:
            Fx = [0j] * NY; Fy = [0j] * NY
        if trace is not None:
            trace['PHI'] = Phi; trace['FX'] = Fx; trace['FY'] = Fy
        if nc_zero:
            Nc = [0j] * NY
        else:
            Nc = [1j * K * c0[i] * ut[i] + dc0[i] * vt[i] for i in range(NY)]
        Rc = [(4.0 * c[i] - cm[i]) / (3.0 * R.DT) + ch_c[i] * ct[i] - Nc[i]
              for i in range(NY)]
        r1 = R.lh2_mv(Rc); r1[0] = 0j; r1[NY - 1] = 0j
        th = R.band_solve(LUth, NY, r1, 2, 2)
        r2 = R.lh2_mv(th); r2[0] = 0j; r2[NY - 1] = 0j
        cn1 = R.band_solve(LUch, NY, r2, 2, 2)
        if trace is not None:
            trace['NC'] = Nc; trace['RC'] = Rc; trace['R1'] = r1
            trace['TH'] = th; trace['R2'] = r2; trace['CN1'] = cn1
        d2hy = R.d2_apply(hy)
        d2hy = [d2hy[i] - K2 * hy[i] for i in range(NY)]
        comm = [comm_c[i] * d2hy[i] for i in range(NY)]
        dhy = R.d1_apply(hy)
        b = [(1j * K * ht[i] + dhy[i]) / R.DT + comm[i] for i in range(NY)]
        if not up_zero:
            fqx = [Fx[i] * rhoinv[i] for i in range(NY)]
            fqy = [Fy[i] * rhoinv[i] for i in range(NY)]
            dfqy = R.d1_apply(fqy)
            divFr = [1j * K * fqx[i] + dfqy[i] for i in range(NY)]
            b = [b[i] + divFr[i] for i in range(NY)]
        she = [R.FD0[a] * ht[a] for a in range(3)]
        she1 = [R.FD1[a] * ht[NY - 3 + a] for a in range(3)]
        d0 = -1j * K * mu_eff_w[0] * sum(she)
        d1_ = -1j * K * mu_eff_w[1] * sum(she1)
        if not up_zero:
            d0 = d0 + Fy[0]
            d1_ = d1_ + Fy[NY - 1]
        b2 = R.lh1_mv(b)
        rhs2 = [0j] * (2 * NY)
        for i in range(1, NY - 1): rhs2[2 * i + 1] = b2[i]
        rhs2[1] = d0; rhs2[2 * NY - 1] = d1_
        if K2 == 0.0:
            rhs2[3] = 0j
        if trace is not None:
            trace['B'] = b; trace['D0'] = d0; trace['D1W'] = d1_
            trace['RHS2'] = rhs2
        if K2 == 0.0:
            Pn = [0j] * NY
            y2 = None
        else:
            y2 = sq.solve(rhs2)
            Pn = [y2[2 * i + 1] for i in range(NY)]
        if trace is not None:
            # v3: PQY2 rides the dump (pin G-C8e names the C7 stage set,
            # which includes PQY2; v2's trace dropped y2)
            trace['PQY2'] = y2 if y2 is not None else [0j] * (2 * NY)
        dp = R.d1_apply(Pn)
        lP = R.lh2_mv(Pn)
        bu = R.lh2_mv([rho[i] * ht[i] / R.DT for i in range(NY)])
        bu = [bu[i] - 1j * K * lP[i] for i in range(NY)]
        if not up_zero:
            lFx = R.lh2_mv(Fx)
            bu = [bu[i] + lFx[i] for i in range(NY)]
        bu[0] = 0j; bu[NY - 1] = 0j
        ldp = R.lh2_mv(dp)
        bv = R.lh2_mv([rho[i] * hy[i] / R.DT for i in range(NY)])
        bv = [bv[i] - ldp[i] for i in range(NY)]
        if not up_zero:
            lFyv = R.lh2_mv(Fy)
            bv = [bv[i] + lFyv[i] for i in range(NY)]
        bv[0] = 0j; bv[NY - 1] = 0j
        un = R.band_solve(LUv, NY, bu, 2, 2)
        if K2 == 0.0:
            vn = [0j] * NY
        else:
            vn = R.band_solve(LUv, NY, bv, 2, 2)
        if trace is not None:
            trace['PN'] = Pn; trace['BU'] = bu; trace['BV'] = bv
            trace['UN'] = un; trace['VN'] = vn
            trace['LUTH'] = LUth; trace['LUCH'] = LUch; trace['LUV'] = LUv
            trace['pq_minpiv'] = sq.minpiv; trace['pq_path'] = sq.path
            trace['mp_th'] = mp_th; trace['mp_ch'] = mp_ch; trace['minpv'] = minpv
        return cn1 + un + vn + Pn + c + u + v + Pp
    return step, dict(kap_uv=kv, minpiv_uv=minpv, kap_pq=sq.kap,
                      minpiv_pq=sq.minpiv, pq_path=sq.path, kap_th=ka_th,
                      minpiv_th=mp_th, kap_ch=ka_ch, minpiv_ch=mp_ch)

# ---- bit-exact comparison helpers ----
def bits(x):
    return struct.pack('<d', x)

def vec_bits_equal(a, b):
    if len(a) != len(b):
        return False
    for xa, xb in zip(a, b):
        if bits(xa.real) != bits(xb.real) or bits(xa.imag) != bits(xb.imag):
            return False
    return True

def first_mismatch(a, b):
    for idx, (xa, xb) in enumerate(zip(a, b)):
        if bits(xa.real) != bits(xb.real) or bits(xa.imag) != bits(xb.imag):
            return idx, xa, xb
    return None

# ---- probe set (pin AMENDMENT 1 F) ----
def probe_modes():
    named = [(0, 0), (0, 1), (1, 0), (127, 0), (128, 0), (1, 1), (128, 128)]
    modes = []
    for ix, iz in named:
        m = ix % NX * NZ + iz   # inverse of the fold (ix in [0, NX) here)
        modes.append(m)
    j = 0
    while len(modes) < 12:
        m = _mix64(5000 + j) % NMODE
        j += 1
        if m not in modes:
            modes.append(m)
    return modes[:12]

def mode_of(ix, iz):
    return ix % NX * NZ + iz

# ---- text dump (C7 discipline: bit-pattern hex, BEGIN/END two-token pairs) ----
def cx(w):
    return '%016x%016x' % (struct.unpack('<Q', struct.pack('<d', w.real))[0],
                           struct.unpack('<Q', struct.pack('<d', w.imag))[0])

def rl(w):
    return '%016x' % struct.unpack('<Q', struct.pack('<d', w))[0]

def dump_vector(lines, name, vec):
    lines.append('BEGIN %s' % name)
    lines.append(' '.join(cx(w) for w in vec))
    lines.append('END %s' % name)

def dump_real_vector(lines, name, vec):
    lines.append('BEGIN %s' % name)
    lines.append(' '.join(rl(w) for w in vec))
    lines.append('END %s' % name)

def band5(LUdense):
    """Dense row-major LU (band_factor return) -> device 5-slot layout
    (LU[i*5 + (j-i+2)]); the dense<->band bit-equality is the A2-rung result."""
    out = []
    for i in range(NY):
        for si in range(5):
            j = i - 2 + si
            out.append(LUdense[i][j] if 0 <= j < NY else 0.0)
    return out

def band3(M):
    out = []
    for i in range(NY):
        for s in range(3):
            c = i - 1 + s
            out.append(float(M[i][c]) if 0 <= c < NY else 0.0)
    return out

def band5m(M):
    out = []
    for i in range(NY):
        for s in range(5):
            c = i - 2 + s
            out.append(float(M[i][c]) if 0 <= c < NY else 0.0)
    return out

# PACKED-EDGE serialization (production init_cfd layout; j0LH/j0RH verbatim
# from the C1-certified PQ_solve_k sole-consumer feed; identical to run_golden_c7)
def j0LH(i):
    l, r = max(i - 1, 0), min(i + 1, NY - 1)
    return l - (i - 1) + r - (i + 1) + i - 1

def j0RH(i):
    l, r = max(i - 2, 0), min(i + 2, NY - 1)
    return l - (i - 2) + r - (i + 2) + i - 2

def band3p(M):
    out = []
    for i in range(NY):
        for a in range(3):
            c = j0LH(i) + a
            out.append(float(M[i][c]) if 0 <= c < NY else 0.0)
    return out

def band5p(M):
    out = []
    for i in range(NY):
        for a in range(5):
            c = j0RH(i) + a
            out.append(float(M[i][c]) if 0 <= c < NY else 0.0)
    return out

# ================================ main ================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['subset', 'full'], default='subset')
    args = ap.parse_args()
    t0 = time.time()
    rep('run_golden_c8 START mode=%s' % args.mode)
    rep('frozen asserts: p2c_compact OK, run_cd OK (%s)' % SHA_RUNCD[:16])

    # ---------------- CTRL-1: mirror vs run_cd, four certified units ----------------
    units = [('bulk', 100), ('attached', 100), ('bulk', 0), ('attached', 0)]
    ctrl_pass = 0
    ctrl_ends = []
    for ui, (cfg, k) in enumerate(units):
        K, K2 = float(k), float(k) * float(k)
        x = state_column(0, NMODE + ui)
        y_ref = R.make_step(cfg, k)[0](x)
        step_p, _ = make_step_p(cfg, K, K2)
        y_new = step_p(x)
        ok = vec_bits_equal(y_ref, y_new)
        mm = None if ok else first_mismatch(y_ref, y_new)
        rep('CTRL-1 %s k=%g: %s%s' % (cfg, k, 'PASS' if ok else 'FAIL',
            '' if ok else ' first_mismatch=%r' % (mm,)))
        ctrl_pass += 1 if ok else 0
        lines = ['CTRLUNIT %d cfg=%s k=%g' % (ui, cfg, k)]
        for ch in range(8):
            dump_vector(lines, 'IN_%s' % TAGS[ch], x[ch * NY:(ch + 1) * NY])
            dump_vector(lines, 'OUT_%s' % TAGS[ch], y_ref[ch * NY:(ch + 1) * NY])
        ctrl_ends += lines
    rep('CTRL-1 SUMMARY: %d/4 PASS' % ctrl_pass)
    if ctrl_pass != 4:
        rep('FATAL: mirror control failed; production instancing FORBIDDEN')
        open('run_golden_c8_out.txt', 'w').write('\n'.join(OUT) + '\n')
        sys.exit(2)

    # ---------------- probe set ----------------
    probes = probe_modes()
    rep('probe modes (%d): %s' % (len(probes),
        ', '.join('(ix=%d,iz=%d)' % mode_rule(m)[:2] for m in probes)))

    dump = ['c8_probe_dump — pin_c8 v3 conventions; bit-pattern hex LE']

    # GLOBAL section: certified shared machinery (mode-independent, from run_cd;
    # band extraction identical to run_golden_c7's certified dump discipline)
    dump.append('BEGIN GLOBAL')   # v3: C7-format BEGIN/END markers
    dump_real_vector(dump, 'Y', list(R.y))
    dump_real_vector(dump, 'LH2U', band3(R.LH2r))
    dump_real_vector(dump, 'RH2U', band5(R.RH2r))
    dump_real_vector(dump, 'LH1U', band3(R.LH1r))
    dump_real_vector(dump, 'RH1U', band5(R.RH1r))
    dump_real_vector(dump, 'LH1P', band3p(R.LH1r))
    dump_real_vector(dump, 'RH1P', band5p(R.RH1r))
    dump_real_vector(dump, 'FD', list(R.FD))
    dump.append('END GLOBAL')

    # per-config base fields (mode-independent; the device consumes these bytes)
    for g, cfg in ((0, 'bulk'), (1, 'attached')):
        B = R.base_fields(0.75 if cfg == 'bulk' else 1.0e-3)
        lines = ['CFG g%d %s y_int=%s' % (g, cfg, cx(0.75 if cfg == 'bulk' else 1.0e-3))]
        for nm in ['rho', 'rhoinv', 'c0', 'fp2', 'mu0h', 'dc0', 'comm_c', 'ch_c', 'mu_t']:
            dump_real_vector(lines, 'BF_%s' % nm.upper(), B[nm])
        lines.append('MUW %s %s' % (rl(B['mu_eff_w'][0]), rl(B['mu_eff_w'][1])))
        dump += lines
    n_probe_pass = 0
    for g, cfg in ((0, 'bulk'), (1, 'attached')):
        for m in probes:
            ix, iz, kx, kz, K, K2 = mode_rule(m)
            x = state_column(g, m)
            tr = {}
            y = make_step_p(cfg, K, K2, trace=tr)[0](x)
            lines = ['UNIT g%d_m%d cfg=%s ix=%d iz=%d K=%s K2=%s' %
                     (g, m, cfg, ix, iz, cx(K), cx(K2))]
            lines.append('kx=%s kz=%s' % (cx(kx), cx(kz)))
            for ch in range(8):
                dump_vector(lines, 'IN_%s' % TAGS[ch], x[ch * NY:(ch + 1) * NY])
            # stage goldens: full set on the 4 structurally-distinct probes,
            # end channels only on the rest
            full = m in (mode_of(0, 0), mode_of(0, 1), mode_of(1, 0), mode_of(128, 128))
            for name in ['CT', 'UT', 'VT', 'HT', 'HY', 'PHI', 'FX', 'FY', 'NC',
                         'RC', 'R1', 'TH', 'R2', 'CN1', 'B', 'RHS2', 'PQY2',
                         'PN', 'BU', 'BV', 'UN', 'VN']:
                if full or name in ('UN', 'VN', 'CN1', 'PN'):
                    dump_vector(lines, name, tr[name])
            if full:
                dump_real_vector(lines, 'LUTH', band5(tr['LUTH']))
                dump_real_vector(lines, 'LUCH', band5(tr['LUCH']))
                dump_real_vector(lines, 'LUV', band5(tr['LUV']))
                # v3: MINPIV/PQPATH as BEGIN/END sections (C7 grammar; the
                # bare-line forms were invisible to parse_order_check's dump
                # walk while a test's parse of them was visible -> asymmetric)
                dump_real_vector(lines, 'MINPIV', [tr['mp_th'], tr['mp_ch'],
                                                   tr['minpv'], tr['pq_minpiv']])
                lines += ['BEGIN PQPATH', tr['pq_path'], 'END PQPATH']
            dump += lines
            n_probe_pass += 1
    dump += ['BEGIN CTRLUNITS'] + ctrl_ends + ['END CTRLUNITS']

    # ---------------- CTRL-2: fp32 input-quantization arm (measurement) ----------------
    rep('CTRL-2 fp32 input-quantization (probe set, measurement only):')
    for g, cfg in ((0, 'bulk'), (1, 'attached')):
        devs = {c: 0.0 for c in CHANS}
        for m in probes[:4]:
            ix, iz, kx, kz, K, K2 = mode_rule(m)
            x = state_column(g, m)
            xq = []
            for w in x:
                req = struct.unpack('f', struct.pack('f', w.real))[0]
                imq = struct.unpack('f', struct.pack('f', w.imag))[0]
                xq.append(complex(float(req), float(imq)))
            y = make_step_p(cfg, K, K2)[0](x)
            yq = make_step_p(cfg, K, K2)[0](xq)
            for ch in range(8):
                for i in range(NY):
                    a = y[ch * NY + i]; bq = yq[ch * NY + i]
                    na = abs(a); nq = abs(bq - a)
                    if na > 0:
                        d = nq / na
                        if d > devs[CHANS[ch]]:
                            devs[CHANS[ch]] = d
            # also bit-count how many elements survived quantization unchanged
            lines = ['FP32UNIT g%d m%d cfg=%s' % (g, m, cfg)]
            for ch in range(8):
                dump_vector(lines, 'INQ_%s' % TAGS[ch], xq[ch * NY:(ch + 1) * NY])
                dump_vector(lines, 'OUTQ_%s' % TAGS[ch], yq[ch * NY:(ch + 1) * NY])
            dump += lines
        rep('  %s: max rel dev per channel: %s' % (cfg,
            ' '.join('%s=%.3e' % (c, devs[c]) for c in CHANS)))

    open('c8_probe_dump.txt', 'w').write('\n'.join(dump) + '\n')
    rep('probe dump written: %d probe units + controls + fp32 units, %d bytes' %
        (n_probe_pass, os.path.getsize('c8_probe_dump.txt')))

    # ---------------- full mode ----------------
    if args.mode == 'full':
        pivmins = dict(mp_th=1e300, mp_ch=1e300, mp_uv=1e300, mp_pq=1e300)
        kx0_classes = {}
        kx0_nonzero_rows = 0
        buf = bytearray()
        tab = bytearray()
        t0f = time.time()
        for g, cfg in ((0, 'bulk'), (1, 'attached')):
            for m in range(NMODE):
                ix, iz, kx, kz, K, K2 = mode_rule(m)
                # v5 fix (v4 STOP at STEP 8, adjudicated): table records are
                # config-independent (pure mode-rule table; test gate
                # NMODE*6*8); accumulate ONCE, not per config pass (v4 wrote
                # 66,048 records = 3,170,304 B).
                if g == 0:
                    tab += struct.pack('<6d', float(ix), float(iz), kx, kz, K, K2)
                tr = {}
                y = make_step_p(cfg, K, K2, trace=tr)[0](state_column(g, m))
                for w in y:
                    buf += struct.pack('<2d', w.real, w.imag)
                pivmins['mp_th'] = min(pivmins['mp_th'], tr['mp_th'])
                pivmins['mp_ch'] = min(pivmins['mp_ch'], tr['mp_ch'])
                pivmins['mp_uv'] = min(pivmins['mp_uv'], tr['minpv'])
                pivmins['mp_pq'] = min(pivmins['mp_pq'], tr['pq_minpiv'])
                assert tr['pq_path'].startswith('banded'), \
                    'DENSE CONTINGENCY at mode %d: %s' % (m, tr['pq_path'])
                if ix == 0:
                    nzr = 0
                    for w in tr['FX']:
                        if bits(w.real) != bits(0.0) or bits(w.imag) != bits(0.0):
                            nzr += 1
                        cls = (bits(w.real), bits(w.imag))
                        kx0_classes[cls] = kx0_classes.get(cls, 0) + 1
                    kx0_nonzero_rows += nzr
                if m % 4096 == 0:
                    rep('  full progress g%d m=%d (%.1f min elapsed)' %
                        (g, m, (time.time() - t0f) / 60.0))
        open('c8_golden.bin', 'wb').write(bytes(buf))
        open('c8_mode_table.bin', 'wb').write(bytes(tab))
        for f in ('c8_golden.bin', 'c8_mode_table.bin'):
            h = hashlib.sha256(open(f, 'rb').read()).hexdigest()
            rep('GOLDEN %s sha256 %s (%d bytes)' % (f, h, os.path.getsize(f)))
        rep('MINPIV ALL-MODES: %s' % ' '.join('%s=%.6g' % kv2
            for kv2 in sorted(pivmins.items())))
        rep('KX0 FX AUDIT: nonzero-bit rows %d/%d; distinct bit classes %d' %
            (kx0_nonzero_rows, 2 * NZ * NY, len(kx0_classes)))
        for cls, cnt in sorted(kx0_classes.items()):
            rep('  class re=%s im=%s x%d' % (cls[0][:16], cls[1][:16], cnt))
        rep('G-C8g: %s' % ('PASS' if min(pivmins.values()) >= 1e-8 else 'FAIL'))
    rep('run_golden_c8 DONE (%.1f s)' % (time.time() - t0))
    open('run_golden_c8_out.txt', 'w').write('\n'.join(OUT) + '\n')

if __name__ == '__main__':
    main()
