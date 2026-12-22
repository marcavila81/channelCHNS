#!/usr/bin/env python3
"""run_golden_c1 — C1 golden values for the (P,q) kernel gate.

Replica of record (verbatim transcription, forms pin pin_c1.md sha 3ff92728...):
build_pq / band_factor / band_kappa / band_solve from the certified run_c4.py
(sha b17d4fdd...) Solve2F banded path, plus the k=0 gauge pin exactly as
certified in run_cd.py (row 3 -> P_1=0, rhs[3]=0). Frozen module p2c_compact.py
(4ad9cee0...) supplies y, LH1/RH1 (compact_pair deriv=1), FD (fd_wall_rows).

Outputs (cert dir):
  golden_c1_pq.json   full golden values (human-readable record)
  c1_golden_dump.txt  bit-pattern hex dump (IEEE754 double bits) for the
                      cluster-side bit-exact comparison (test_c1_pq)

Units: {bulk,attached} x {k=0 (pinned), k=100}. rhs2 = deterministic complex
vector (random.Random(41), gauss) with the certified STRUCTURE: odd interior
rows = (LH1*b)[i], wall rows = d0/d1 (deterministic), even rows 0, pinned row 0.
"""
import json, random, struct, hashlib, os
from math import factorial, tanh, sqrt

DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(DIR)
import sys; sys.path.insert(0, DIR)
import numpy as np  # project shim
from p2c_compact import PARAMS, y_map, compact_pair, fd_wall_rows

MOD_SHA = hashlib.sha256(open('p2c_compact.py','rb').read()).hexdigest()
assert MOD_SHA == '4ad9cee0086220865c93800432e500826c73b572bf99a0b62713f9dc7569be80', MOD_SHA

NY = 257
P = dict(PARAMS)
LY = P['LY']
DT = 5e-5
RHO_R = P['rho_r']
MU_R = 0.1
RE = P['Re']
K2 = 1.0e4
ML = 6; MU_ = 6; NB = 13

y = y_map(NY, LY, P['p_y'])
LH1, RH1 = compact_pair(y, deriv=1)
LH1r = [[float(LH1[i][j]) for j in range(NY)] for i in range(NY)]
RH1r = [[float(RH1[i][j]) for j in range(NY)] for i in range(NY)]
FD = [float(x) for x in fd_wall_rows(y)]
FD0 = FD[0:3]; FD1 = FD[7:10]

def band_factor(rows, n, ml, mu_):
    A = [list(r) for r in rows]
    for k in range(n):
        pivval = A[k][k]
        if pivval == 0.0: raise ZeroDivisionError('singular col %d' % k)
        for i in range(k + 1, min(n, k + ml + 1)):
            m = A[i][k] / pivval
            A[i][k] = m
            if m != 0.0:
                rowi = A[i]; rowk = A[k]
                for j in range(k + 1, min(n, k + ml + mu_ + 1)):
                    rowi[j] -= m * rowk[j]
    return A

def band_kappa(A, n):
    dia = [abs(A[i][i]) for i in range(n)]
    return max(dia) / max(min(dia), 1e-300)

def band_solve(A, n, rhs, ml, mu_):
    b = list(rhs)
    for i in range(1, n):
        s = b[i]
        for j in range(max(0, i - ml), i): s -= A[i][j] * b[j]
        b[i] = s
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = b[i]
        for j in range(i + 1, min(n, i + ml + mu_ + 1)): s -= A[i][j] * x[j]
        x[i] = s / A[i][i]
    return x

def lh1_mv(v):
    return [sum(LH1r[i][j] * v[j] for j in range(max(0, i - 1), min(NY, i + 2)))
            for i in range(NY)]

def build_pq(k2, rhoinv, gauge_pin):
    n2 = 2 * NY
    M = [[0.0] * n2 for _ in range(n2)]
    for i in range(NY):
        r = 2 * i
        for j in range(max(0, i - 1), min(NY, i + 2)):
            M[r][2 * j] += LH1r[i][j]
        for j in range(max(0, i - 2), min(NY, i + 3)):
            M[r][2 * j + 1] -= RH1r[i][j]
    for a in range(3):
        M[1][2 * a + 1] += FD0[a]
        M[2 * NY - 1][2 * (NY - 3 + a) + 1] += FD1[a]
    for i in range(1, NY - 1):
        r = 2 * i + 1
        for j in range(max(0, i - 2), min(NY, i + 3)):
            M[r][2 * j] += RH1r[i][j] * rhoinv[j]
            M[r][2 * j + 1] -= k2 * LH1r[i][j] * rhoinv[j]
    if gauge_pin:
        M[3] = [0.0] * n2
        M[3][3] = 1.0
    return M

def base_fields(y_int):
    """run_c4 base_fields verbatim: rho, rhoinv (real fields from c0)."""
    c0 = [tanh((yy - y_int) / (sqrt(2.0) * P['Cn'])) for yy in y]
    rho = [1.0 + 0.5 * (RHO_R - 1.0) * (c0[i] + 1.0) for i in range(NY)]
    rhoinv = [1.0 / rho[i] for i in range(NY)]
    return rho, rhoinv

def band_view(rows, n):
    """13-entry banded view: row i, cols i-6..i+6 (clipped, zeros outside)."""
    out = []
    for i in range(n):
        out.append([rows[i][j] if 0 <= j < n else 0.0
                    for j in range(i - ML, i + ML + 1)])
    return out

rng = random.Random(41)
bvec = [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(NY)]
D0 = complex(rng.gauss(0, 1), rng.gauss(0, 1))
D1 = complex(rng.gauss(0, 1), rng.gauss(0, 1))

def make_unit(cfg, k2, pin):
    y_int = 0.75 if cfg == 'bulk' else 1.0e-3
    rho, rhoinv = base_fields(y_int)
    M = build_pq(k2, rhoinv, gauge_pin=pin)
    n2 = 2 * NY
    LU = band_factor(M, n2, ML, MU_)
    kap = band_kappa(LU, n2)
    minpiv = min(abs(LU[i][i]) for i in range(n2))
    b2 = lh1_mv(bvec)
    rhs2 = [0j] * n2
    for i in range(1, NY - 1): rhs2[2 * i + 1] = b2[i]
    rhs2[1] = D0; rhs2[n2 - 1] = D1
    if pin:
        rhs2[3] = 0j   # gauge pin: pinned row rhs = 0 (Amendment 1)
    x = band_solve(LU, n2, rhs2, ML, MU_)
    # residual ||M x - b|| / ||b|| (complex, banded rows only)
    num = 0.0; den = 0.0
    for i in range(n2):
        s = 0j
        for j in range(max(0, i - ML), min(n2, i + ML + 1)):
            s += M[i][j] * x[j]
        num += abs(s - rhs2[i]) ** 2
        den += abs(rhs2[i]) ** 2
    res = (num / den) ** 0.5
    # kernel inputs (band-compressed, production init_cfd layout): the
    # j0LH/j0RH mapping transcribed verbatim from mod_compFD.cu
    def j0LH(i):
        l, r = max(i - 1, 0), min(i + 1, NY - 1)
        return l - (i - 1) + r - (i + 1) + i - 1
    def j0RH(i):
        l, r = max(i - 2, 0), min(i + 2, NY - 1)
        return l - (i - 2) + r - (i + 2) + i - 2
    LH1b = [[LH1r[i][j0LH(i) + a] if 0 <= j0LH(i) + a < NY else 0.0 for a in range(3)] for i in range(NY)]
    RH1b = [[RH1r[i][j0RH(i) + a] if 0 <= j0RH(i) + a < NY else 0.0 for a in range(5)] for i in range(NY)]
    return dict(cfg=cfg, k2=k2, pin=pin, n2=n2, kappa=kap, minpiv=minpiv,
                M=band_view(M, n2), LU=band_view(LU, n2),
                piv=[LU[i][i] for i in range(n2)],
                rhs=[[z.real, z.imag] for z in rhs2],
                sol=[[z.real, z.imag] for z in x], res=res,
                inputs=dict(LH1b=LH1b, RH1b=RH1b, rhoinv=list(rhoinv),
                            FD=list(FD), k2=k2))

units = [make_unit('bulk', 1.0e4, False),
         make_unit('attached', 1.0e4, False),
         make_unit('bulk', 0.0, True),
         make_unit('attached', 0.0, True)]

out = dict(module_sha=MOD_SHA, replica_shas=dict(
              run_c4='b17d4fddd7e75423bc32895fbb9dd67c696fe68330406e3ca844809138d15dc7',
              run_cd='d0e140570a14e96ae3d01862910812b59939be9ed8ddf931411d03e0e4ae606e'),
          pin_sha='3ff927280a3695302da54eea12dd5491741973e93a596fd8d36bb7ce7a633a7f',
          NY=NY, ML=ML, MU=MU_, units=units)
with open('golden_c1_pq.json', 'w') as f:
    json.dump(out, f)

# ---- bit-pattern dump for the cluster test ----
def hx(v):
    return '%016x' % struct.unpack('<Q', struct.pack('<d', float(v)))[0]

lines = []
for u in units:
    tag = '%s_k%g%s' % (u['cfg'], u['k2'], '_pin' if u['pin'] else '')
    lines.append('UNIT %s' % tag)
    lines.append('N2 %d ML %d MU %d' % (u['n2'], ML, MU_))
    lines.append('KAPPA %s MINPIV %s RES %s' % (hx(u['kappa']), hx(u['minpiv']), hx(u['res'])))
    # kernel inputs (the test runs the kernel from these; nothing re-derived
    # on the C++ side — the replica's inputs ARE the gate's inputs)
    inp = u['inputs']
    lines.append('BEGIN IN_LH1')
    for row in inp['LH1b']:
        lines.append(' '.join(hx(v) for v in row))
    lines.append('END IN_LH1')
    lines.append('BEGIN IN_RH1')
    for row in inp['RH1b']:
        lines.append(' '.join(hx(v) for v in row))
    lines.append('END IN_RH1')
    lines.append('BEGIN IN_RHOINV')
    lines.append(' '.join(hx(v) for v in inp['rhoinv']))
    lines.append('END IN_RHOINV')
    lines.append('BEGIN IN_FD')
    lines.append(' '.join(hx(v) for v in inp['FD']))
    lines.append('END IN_FD')
    lines.append('K2 %s' % hx(inp['k2']))
    for name in ('M', 'LU'):
        lines.append('BEGIN %s' % name)
        for row in u[name]:
            lines.append(' '.join(hx(v) for v in row))
        lines.append('END %s' % name)
    lines.append('BEGIN RHS')
    for re_, im_ in u['rhs']:
        lines.append('%s %s' % (hx(re_), hx(im_)))
    lines.append('END RHS')
    lines.append('BEGIN SOL')
    for re_, im_ in u['sol']:
        lines.append('%s %s' % (hx(re_), hx(im_)))
    lines.append('END SOL')
with open('c1_golden_dump.txt', 'w') as f:
    f.write('\n'.join(lines) + '\n')

print('units:')
for u in units:
    print('  %s_k%g%s: kappa=%.6e minpiv=%.9e res=%.3e' % (
        u['cfg'], u['k2'], ' pin' if u['pin'] else '', u['kappa'], u['minpiv'], u['res']))
print('k=100 anchors vs C-D recorded: bulk 2.934211e9 attached 4.617150e9')
