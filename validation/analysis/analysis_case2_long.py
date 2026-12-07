#!/usr/bin/env python3
"""case2_long80 analysis (steps 4a-h, predictions P9-P13). Report-only."""
import numpy as np, math, glob, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'case2_long80_data')
NY,NX,NZ,LX,LY,LZ,Cn = 129,78,39,3.0,5.0,3.0,0.05
NXP = 3*NX//2
y = np.array([0.5*LY*(1-math.cos(math.pi*i/(NY-1))) for i in range(NY)])
x = LX*(np.arange(NXP)/NXP-0.5)
CASE = os.path.join(HERE, '..', 'case2_yl_equilibrium', 'case2_yl_equilibrium_fast.json')
import json
case = json.load(open(CASE))
prof = os.path.join(os.path.dirname(CASE), 'ic', 'case2_yl_profile.txt')
pr, ph = np.loadtxt(prof, unpack=True)

def cross(vals, coords):
    s=np.sign(vals); idx=np.where(np.diff(s)!=0)[0]
    return [coords[i]+vals[i]/(vals[i]-vals[i+1])*(coords[i+1]-coords[i]) for i in idx]

def landmarks(c):
    ax=int(np.argmin(np.abs(x)))
    hc=cross(c[:,ax],y); h=max(hc) if hc else float('nan')
    wc=[abs(cc) for cc in cross(c[0,:],x)]; r0=float(np.mean(wc)) if wc else float('nan')
    rmax,y_at=0.0,float('nan')
    for i in range(NY):
        pos=[cc for cc in cross(c[i,:],x) if cc>0]
        if pos and max(pos)>rmax: rmax,y_at=max(pos),y[i]
    return h,r0,rmax,y_at

def shape_vs_member(c):
    y_if = np.full(NXP, np.nan)
    for j in range(NXP):
        col=c[:,j]; above=col>0.0
        cr=np.where(above[:-1]!=above[1:])[0]
        if len(cr)==0: continue
        k=cr[-1]
        y_if[j]=y[k]+(0.0-col[k])*(y[k+1]-y[k])/(col[k+1]-col[k])
    m=~np.isnan(y_if)&(np.abs(x)<=pr[0])
    o=np.argsort(pr); hm=np.interp(np.abs(x[m]),pr[o],ph[o])
    d=y_if[m]-hm
    return float(np.mean(d)), float(np.sqrt(np.mean(d**2)))

plns = sorted(glob.glob(os.path.join(D,'pln_*.bin')), key=lambda p: float(os.path.basename(p)[4:-4]))
ts = [float(os.path.basename(p)[4:-4]) for p in plns]
L = {}
S = {}
for tp,p in zip(ts,plns):
    c = np.fromfile(p,dtype='<f4').reshape(NY,NXP)
    L[tp] = landmarks(c)
    S[tp] = shape_vs_member(c)

print("=== h. landmark trajectories ===")
for tp in ts:
    h,r0,rmax,yat = L[tp]
    print(f"  t={tp:6.2f}  h={h:.5f}  r0={r0:.5f}  rmax={rmax:.5f}")

def nearest(target):
    return min(ts, key=lambda t: abs(t-target))

# a. reproducibility vs yesterday's reference at t=0.75
t075 = nearest(0.75)
h,r0,rmax,_ = L[t075]
print(f"\n=== a. reproducibility at t={t075} (ref h=1.6409 r0=0.4162 rmax=0.7545) ===")
print(f"  h={h:.4f} (d{h-1.6409:+.2e})  r0={r0:.4f} (d{r0-0.4162:+.2e})  rmax={rmax:.4f} (d{rmax-0.7545:+.2e})")

# b. landmark drift t=40 plane -> last plane
t40 = nearest(40.0); tlast = ts[-1]
print(f"\n=== b. landmark drift t={t40} -> t={tlast} ===")
dmax = 0.0
for nm,i in (('h',0),('r0',1),('rmax',2)):
    d = abs(L[tlast][i]-L[t40][i]); dmax=max(dmax,d)
    print(f"  {nm}: {L[t40][i]:.5f} -> {L[tlast][i]:.5f}  |d|={d:.3e}")
print(f"  max abs change = {dmax:.3e}")

# c,d,e,g from time series
tsY, ycg, vol = np.loadtxt(os.path.join(D,'ycg.txt'), unpack=True)
Dg = np.loadtxt(os.path.join(D,'diag_v_int.txt'))
t, umax, urms, Ifrac, Mw, Mws = Dg[:,0], Dg[:,1], Dg[:,2], Dg[:,3], Dg[:,6], Dg[:,8]

def slope_pct10t(tt, vv, a, b):
    m=(tt>=a)&(tt<=b)
    return float(np.polyfit(tt[m], vv[m], 1)[0]*10.0)

print("\n=== c. V_drop relative slope (%/10t) ===")
for a,b in ((10,40),(40,80)):
    m=(tsY>=a)&(tsY<=b)
    rel = vol[m]/vol[0]
    sl = float(np.polyfit(tsY[m], rel, 1)[0]*100*10)
    print(f"  [{a},{b}]: {sl:+.4f} %/10t")
print("=== d. Ifrac slope (/10t) ===")
for a,b in ((10,40),(40,80)):
    print(f"  [{a},{b}]: {slope_pct10t(t, Ifrac, a, b):+.4e}/10t")
m40 = t<=40
print(f"=== e. M_int_w: first={Mw[0]:.6f} max={Mw.max():.6f} at t={t[Mw.argmax()]:.2f} t40={Mw[np.argmin(np.abs(t-40))]:.6f} last={Mw[-1]:.6f}")
m40i = int(np.argmin(np.abs(t-40)))
print(f"  |M_int_w(last)/M_int_w(t=40)-1| = {abs(Mw[-1]/Mw[m40i]-1):.3e}")
print(f"  M_int_w_s last={Mws[-1]:.6f};  M_int_w-M_int_w_s: {Mw[0]-Mws[0]:.3e} -> {Mw[-1]-Mws[-1]:.3e}")
print(f"=== g. umax_cap: max over run {umax.max():.4e} at t={t[umax.argmax()]:.2f}; max over [40,80] {umax[t>=40].max():.4e} (yesterday 0.0321)")

# f. shape vs member at t~1 and last
t1 = nearest(1.0)
print(f"\n=== f. shape vs member (|x|<=r0) ===")
print(f"  t={t1}: mean {S[t1][0]:+.4e} rms {S[t1][1]:.4e}   (t=0.75 corrected: mean -1.1873e-02 rms 1.2000e-02)")
print(f"  t={tlast}: mean {S[tlast][0]:+.4e} rms {S[tlast][1]:.4e}")

# mu-flatness at last plane
c = np.fromfile(plns[-1],dtype='<f4').reshape(NY,NXP)
dx=LX/NXP
d2x=np.gradient(np.gradient(c,dx,axis=1,edge_order=2),dx,axis=1,edge_order=2)
d2y=np.gradient(np.gradient(c,y,axis=0,edge_order=2),y,axis=0,edge_order=2)
mu=-Cn**2*(d2x+d2y)+c**3-c
print("\n=== mu-flatness at last plane ===")
mus={}
for nm,m in (("liquid",c>0.9),("gas",c<-0.9),("interface",np.abs(c)<=0.9)):
    mus[nm]=(float(mu[m].mean()),float(mu[m].std()),int(m.sum()))
    print(f"  mu[{nm}]: mean {mus[nm][0]:+.4e} std {mus[nm][1]:.4e} n={mus[nm][2]}")

# fold-crossing watch: r0 collapse
print("\n=== h2. fold-crossing watch: min r0 over run ===")
minr0 = min(L[tp][1] for tp in ts)
print(f"  min r0 = {minr0:.5f} at t={min(ts,key=lambda tp:L[tp][1]):.2f} (member r0=0.4203; collapse would show r0->0 with h dropping)")

print("\n=== PREDICTION SCORECARD ===")
sl_v40 = None
m=(tsY>=40)&(tsY<=80); sl_v40=float(np.polyfit(tsY[m], vol[m]/vol[0],1)[0]*100*10)
m=(tsY>=10)&(tsY<=40); sl_v10=float(np.polyfit(tsY[m], vol[m]/vol[0],1)[0]*100*10)
sl_i40 = slope_pct10t(t, Ifrac, 40, 80); sl_i10 = slope_pct10t(t, Ifrac, 10, 40)
p9 = abs(sl_v40)<=0.1 and abs(sl_i40)<=0.1
print(f"P9  V_drop/Ifrac slopes [40,80] <= 0.1%/10t: V {sl_v40:+.4f}%/10t, Ifrac {sl_i40:+.4e}/10t -> {'HIT' if p9 else 'MISS'}")
p10 = abs(S[tlast][0]) <= 1.54e-2 and S[tlast][0] >= S[t1][0] - 1e-12   # +/-30% of corrected anchor -1.1873e-2
print(f"P10 shape mean at last plane {S[tlast][0]:+.4e} within 1.54e-2 of corrected anchor -1.1873e-2 and not more negative than t={t1} ({S[t1][0]:+.4e}) -> {'HIT' if p10 else 'MISS'}")
p11 = abs(Mw[-1]/Mw[m40i]-1) <= 1e-3
print(f"P11 |M_int_w(end)/M_int_w(t40)-1| = {abs(Mw[-1]/Mw[m40i]-1):.3e} <= 1e-3 -> {'HIT' if p11 else 'MISS'}")
p12 = dmax <= 0.01
print(f"P12 landmark drift t40->end = {dmax:.3e} <= 0.01 -> {'HIT' if p12 else 'MISS'}")
p13 = mus['interface'][1] < 5.76e-2 and abs(mus['liquid'][0]-2.06e-2)<=0.01 and abs(mus['gas'][0]-1.25e-2)<=0.01
print(f"P13 mu: interface std {mus['interface'][1]:.4e} < 5.76e-2; liquid {mus['liquid'][0]:+.4e} (plat +2.06e-2); gas {mus['gas'][0]:+.4e} (plat +1.25e-2) -> {'HIT' if p13 else 'MISS'}")
