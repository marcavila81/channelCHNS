#!/usr/bin/env python3
"""sim_c1_kernel — Python execution of the C1 kernel's EXACT algorithm
(band-view AB[13], bounds-checked pivot reads, fused forward, bounds-checked
back substitution — mod_pq.cu verbatim), compared BIT-EXACTLY against the
golden dump from run_golden_c1.py. This validates the kernel DESIGN (operation
order) before any GPU exists; the cluster test then validates the .cu
transcription of this algorithm against the same golden values.
"""
import json, struct, os, sys

DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(DIR)
G = json.load(open('golden_c1_pq.json'))
NY = G['NY']; ML = G['ML']; MU_ = G['MU']; NB = 13

def bits(d):
    return struct.unpack('<Q', struct.pack('<d', float(d)))[0]

def kernel_sim(u):
    """mod_pq.cu PQ_solve_k in Python, same loops/ops."""
    n2 = u['n2']; inp = u['inputs']; k2 = inp['k2']
    LH1b = inp['LH1b']; RH1b = inp['RH1b']; rhoinv = inp['rhoinv']; FD = inp['FD']
    AB = [[0.0] * NB for _ in range(n2)]

    def j0LH(i):
        l, r = max(i - 1, 0), min(i + 1, NY - 1)
        return l - (i - 1) + r - (i + 1) + i - 1
    def j0RH(i):
        l, r = max(i - 2, 0), min(i + 2, NY - 1)
        return l - (i - 2) + r - (i + 2) + i - 2

    # assembly (slot loop incl. zero slots, bit-preserving; canvas 15.3)
    # interleaved columns: q-channel col = 2j, P-channel col = 2j+1
    for i in range(NY):
        r = 2 * i
        j0 = j0LH(i)
        for a in range(3):
            j = j0 + a
            if 0 <= j < NY:
                d = 2 * j - r + ML
                if 0 <= d < NB:
                    AB[r][d] += LH1b[i][a]
        j0 = j0RH(i)
        for a in range(5):
            j = j0 + a
            if 0 <= j < NY:
                d = 2 * j + 1 - r + ML
                if 0 <= d < NB:
                    AB[r][d] -= RH1b[i][a]
    for a in range(3):
        col = 2 * a + 1; d = col - 1 + ML; AB[1][d] += FD[a]
        col = 2 * (NY - 3 + a) + 1; d = col - (n2 - 1) + ML; AB[n2 - 1][d] += FD[7 + a]
    for i in range(1, NY - 1):
        r = 2 * i + 1
        j0 = j0RH(i)
        for a in range(5):
            j = j0 + a
            if 0 <= j < NY:
                d = 2 * j - r + ML
                if 0 <= d < NB:
                    AB[r][d] += RH1b[i][a] * rhoinv[j]
        j0 = j0LH(i)
        for a in range(3):
            j = j0 + a
            if 0 <= j < NY:
                d = 2 * j + 1 - r + ML
                if 0 <= d < NB:
                    AB[r][d] -= k2 * LH1b[i][a] * rhoinv[j]
    if k2 == 0.0:
        AB[3] = [0.0] * NB
        AB[3][ML] = 1.0

    # G-C1a compare
    badA = 0
    for r in range(n2):
        for d in range(NB):
            if bits(AB[r][d]) != bits(u['M'][r][d]): badA += 1

    # elimination + fused forward
    n2c = n2
    rhs = u['rhs']; x = [[rhs[i][0], rhs[i][1]] for i in range(n2)]
    for k in range(n2c):
        piv = AB[k][ML]
        iend = min(n2c, k + ML + 1)
        for i in range(k + 1, iend):
            dk = ML - (i - k)
            m = AB[i][dk] / piv
            AB[i][dk] = m
            if m != 0.0:
                jend = min(n2c, k + ML + MU_ + 1)
                for j in range(k + 1, jend):
                    di = j - i + ML
                    if di < 0 or di >= NB: continue
                    dkj = j - k + ML
                    akj = AB[k][dkj] if dkj < NB else 0.0
                    AB[i][di] -= m * akj
            x[i][0] -= m * x[k][0]
            x[i][1] -= m * x[k][1]

    # G-C1b compare (LU bands)
    badL = 0
    for r in range(n2):
        for d in range(NB):
            if bits(AB[r][d]) != bits(u['LU'][r][d]): badL += 1
    dia = [abs(AB[r][ML]) for r in range(n2)]
    kap = max(dia) / max(min(dia), 1e-300)
    mpv = min(dia)

    # back substitution (bounds-checked reads; the s -= 0.0*x ops kept)
    for i in range(n2c - 1, -1, -1):
        sr, si = x[i]
        jend = min(n2c, i + ML + MU_ + 1)
        for j in range(i + 1, jend):
            di = j - i + ML
            a = AB[i][di] if di < NB else 0.0
            sr -= a * x[j][0]
            si -= a * x[j][1]
        piv = AB[i][ML]
        x[i][0] = sr / piv
        x[i][1] = si / piv

    badS = sum(1 for i in range(n2)
               if bits(x[i][0]) != bits(u['sol'][i][0])
               or bits(x[i][1]) != bits(u['sol'][i][1]))
    return badA, badL, bits(kap) == bits(u['kappa']), bits(mpv) == bits(u['minpiv']), badS

ok = True
for u in G['units']:
    tag = '%s_k%g%s' % (u['cfg'], u['k2'], '_pin' if u['pin'] else '')
    badA, badL, kapok, mpvok, badS = kernel_sim(u)
    line = '%-18s G-C1a %s (%d) | G-C1b %s (%d) | kap/mpv bits %s/%s | G-C1c %s (%d)' % (
        tag, 'PASS' if badA == 0 else 'FAIL', badA,
        'PASS' if badL == 0 else 'FAIL', badL,
        'PASS' if kapok else 'FAIL', 'PASS' if mpvok else 'FAIL',
        'PASS' if badS == 0 else 'FAIL', badS)
    print(line)
    ok = ok and badA == 0 and badL == 0 and kapok and mpvok and badS == 0
print('KERNEL-DESIGN SIMULATION:', 'ALL BIT-EXACT' if ok else 'MISMATCH — kernel design or transcription bug')
