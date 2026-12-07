#!/usr/bin/env python3
"""case3 detachment-rise analysis (Task 5). Usage: case3_analysis.py <rung_dir> <rung_name>
Prints per-rung metrics, scores P2-P7 (inline bands from the Part 6 prompt),
writes landmarks.png + metrics.json into the rung dir."""
import numpy as np, math, glob, os, json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1]; NAME = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(D)
NY,NX,NZ,LX,LY,LZ,Cn = 257,156,78,3.0,5.0,3.0,0.025
NXP=3*NX//2
WE=10.042
y=np.array([0.5*LY*(1-math.cos(math.pi*i/(NY-1))) for i in range(NY)])
x=LX*(np.arange(NXP)/NXP-0.5)
def cross(vals,coords):
    s=np.sign(vals); idx=np.where(np.diff(s)!=0)[0]
    return [coords[i]+vals[i]/(vals[i]-vals[i+1])*(coords[i+1]-coords[i]) for i in idx]
def landmarks(c):
    ax=int(np.argmin(np.abs(x)))
    hc=cross(c[:,ax],y); h=max(hc) if hc else np.nan
    wc=[abs(cc) for cc in cross(c[0,:],x)]; r0=float(np.mean(wc)) if wc else np.nan
    rmax=0.0; yat=np.nan
    for i in range(NY):
        pos=[cc for cc in cross(c[i,:],x) if cc>0]
        if pos and max(pos)>rmax: rmax=max(pos); yat=y[i]
    return h,r0,rmax,yat

plns=sorted(glob.glob(D+'/pln_*.bin'), key=lambda p: float(os.path.basename(p)[4:-4]))
ts=np.array([float(os.path.basename(p)[4:-4]) for p in plns])
H=[];R0=[];RM=[]
for p in plns:
    h,r0,rm,_=landmarks(np.fromfile(p,dtype='<f4').reshape(NY,NXP)); H.append(h);R0.append(r0);RM.append(rm)
H,R0,RM=map(np.array,(H,R0,RM))

_y=np.loadtxt(D+'/ycg.txt'); tsY,ycg,vol=_y[:,0],_y[:,1],_y[:,2]
Dg=np.loadtxt(D+'/diag_v_int.txt'); nc=Dg.shape[1]
Dg=np.asarray(Dg,dtype=float)
t,umax,urms,Ifrac = Dg[:,0],Dg[:,1],Dg[:,2],Dg[:,3]
Mw,Mwi,Mws = Dg[:,6],Dg[:,7],Dg[:,8]
cmax,cmin,Sle,Sge = Dg[:,12],Dg[:,13],Dg[:,14],Dg[:,15]
Mwb,Mwt = Dg[:,16],Dg[:,17]

print(f"===== {NAME}  ({D}) =====")
print(f"rows: ycg {len(tsY)} (t {tsY[0]:.3f}..{tsY[-1]:.3f}), diag {len(t)}, planes {len(ts)}")
print(f"V_drop: {vol[0]:.4f} -> {vol[-1]:.4f} ({(vol[-1]/vol[0]-1):+.3%})")
print(f"M_int_w: {Mw[0]:.6f} -> {Mw[-1]:.6f} ({(Mw[-1]/Mw[0]-1):+.4%}); M_int_w-M_int_w_s end {Mw[-1]-Mws[-1]:.2e}")
print(f"bands bot/int/top at t0: {Mwb[0]:.5f} {Mwi[0]:.5f} {Mwt[0]:.6f}  at end: {Mwb[-1]:.5f} {Mwi[-1]:.5f} {Mwt[-1]:.6f}")
print(f"cmax {cmax[0]:.4f}->{cmax[-1]:.4f} (max {cmax.max():.4f}); cmin {cmin[0]:.4f}->{cmin[-1]:.4f} (min {cmin.min():.4f})")
print(f"S_liq_ex {Sle[0]:.3e}->{Sle[-1]:.3e}; S_gas_ex {Sge[0]:.3e}->{Sge[-1]:.3e}")
print(f"umax max {umax.max():.4e} at t={t[umax.argmax()]:.2f}; urms max {urms.max():.4e}")

# 10t-window LS slopes of ycg
print("ycg 10t-window slopes (U):")
slopes={}
for a in range(0, int(tsY[-1])//10*10, 10):
    b=a+10
    m=(tsY>=a)&(tsY<b)
    if m.sum()>2:
        s=float(np.polyfit(tsY[m],ycg[m],1)[0]); slopes[a]=s
        print(f"  [{a:3d},{b:3d}): U={s:.5f}")
# terminal fit: last 10t window before stop
last_a=max(slopes) if slopes else 0
m=(tsY>=last_a)&(tsY<=tsY[-1])
U_inf=float(np.polyfit(tsY[m],ycg[m],1)[0])
# window scatter: std of slopes over last 3 windows
sl=list(slopes.values())[-3:]
print(f"U_inf (last 10t [{last_a},{tsY[-1]:.1f}]): {U_inf:.5f}  window scatter(std of last3) {np.std(sl):.5f}")

# departure: r0 collapse and/or ycg leaving plateau
t_dep=np.nan; V_dep=np.nan
for i in range(len(ts)):
    if R0[i] < 0.5*R0[0]:
        t_dep=ts[i]; V_dep=float(np.interp(t_dep,tsY,vol)); break
if np.isnan(t_dep):
    # ycg leaving plateau: first plane where ycg > ycg[0]+0.05
    for i in range(1,len(tsY)):
        if ycg[i] > ycg[0]+0.05:
            t_dep=tsY[i]; V_dep=vol[i]; break
print(f"t_dep={t_dep:.3f}  V_dep={V_dep:.4f}  (fold V*=2.1153)  r0: {R0[0]:.4f}->{R0[-1]:.4f}, min r0 {R0.min():.4f} at t={ts[int(R0.argmin())]:.2f}")
print(f"landmarks: h {H[0]:.4f}->{H[-1]:.4f}; rmax {RM[0]:.4f}->{RM[-1]:.4f}")

# P5: M_int_w drift per 10t during rise (post t_dep if any)
if not np.isnan(t_dep):
    m=(t>=t_dep)&(t<=tsY[-1])
else:
    m=t>=tsY[-1]-10
if m.sum()>2:
    p5=float(abs(np.polyfit(t[m],Mw[m],1)[0])*10/Mw[0]*100)
    print(f"P5: |M_int_w slope| during rise = {p5:.4f}%/10t (band 0.3%/10t) -> {'HIT' if p5<=0.3 else 'MISS'}")
# We_d with U_inf and d=2*rmax(end)
d=2*RM[-1]; We_d=U_inf**2*d*WE
print(f"We_d = U_inf^2 * 2*rmax * We = {U_inf:.5f}^2 * {d:.4f} * {WE} = {We_d:.4f} (P7 band <= 0.11)")

# shape D(t): rmax deviation from equivalent sphere R_eq=(3V/4pi)^(1/3)
Req=(3*vol[-1]/(4*math.pi))**(1/3)
Dt=RM-Req
print(f"shape D(t)=rmax-R_eq(end): t0 {Dt[0]:+.4f} tmid {Dt[len(Dt)//2]:+.4f} end {Dt[-1]:+.4f}")

# plots
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].plot(tsY,ycg,'o-',ms=2); ax[0].set_xlabel('t'); ax[0].set_ylabel('<y>_cg'); ax[0].set_title(f'{NAME} cg (U_inf last10t {U_inf:.4f})')
ax[1].plot(tsY,vol/vol[0],'o-',ms=2); ax[1].plot(t,Mw/Mw[0],'s-',ms=2,label='M_int_w/M(0)'); ax[1].legend(); ax[1].set_xlabel('t'); ax[1].set_title('V_drop/V0, M_int_w')
fig.tight_layout(); fig.savefig(D+'/ycg_timeseries.png',dpi=150); plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].plot(ts,H,'o-',ms=2,label='h'); ax[0].plot(ts,R0,'s-',ms=2,label='r0'); ax[0].plot(ts,RM,'^-',ms=2,label='rmax'); ax[0].legend(); ax[0].set_title('landmarks'); ax[0].set_xlabel('t')
ax[1].plot(t,Mwb,'o-',ms=2,label='bot'); ax[1].plot(t,Mwi,'s-',ms=2,label='int'); ax[1].plot(t,Mwt,'^-',ms=2,label='top'); ax[1].legend(); ax[1].set_title('band phase volumes'); ax[1].set_xlabel('t')
fig.tight_layout(); fig.savefig(D+'/landmarks.png',dpi=150); plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].semilogy(t,umax,'o-',ms=2); ax[0].set_title('umax'); ax[0].set_xlabel('t')
ax[1].plot(t,cmax,'o-',ms=2,label='cmax'); ax[1].plot(t,cmin,'s-',ms=2,label='cmin'); ax[1].axhline(1,color='k',ls=':'); ax[1].axhline(-1,color='k',ls=':'); ax[1].legend(); ax[1].set_title('c extrema'); ax[1].set_xlabel('t')
fig.tight_layout(); fig.savefig(D+'/diag_currents_csat.png',dpi=150); plt.close(fig)
fig,ax=plt.subplots(1,1,figsize=(6,4))
ax.semilogy(t,Sle,'o-',ms=2,label='S_liq_ex'); ax.semilogy(t,Sge,'s-',ms=2,label='S_gas_ex'); ax.legend(); ax.set_xlabel('t'); ax.set_title('excess sums')
fig.tight_layout(); fig.savefig(D+'/diag_excess.png',dpi=150); plt.close(fig)

# (a) pinch detection: first plane whose wall row has no positive cells
#     (fallback: first plane with r0 < 0.02)
t_pinch=None; V_pinch=None
for i in range(len(ts)):
    c=np.fromfile(plns[i],dtype='<f4').reshape(NY,NXP)
    if not np.any(c[0,:]>0.0):
        t_pinch=float(ts[i]); break
if t_pinch is None:
    for i in range(len(ts)):
        if R0[i]<0.02:
            t_pinch=float(ts[i]); break
if t_pinch is not None:
    V_pinch=float(np.interp(t_pinch,tsY,vol))
print(f"t_pinch={t_pinch}  V_drop(t_pinch)={V_pinch:.4f}" if t_pinch is not None else "t_pinch: none detected")

# (b) post-pinch terminal ycg slope: LS over the last 10t before stop/end
t_end=float(tsY[-1])
m=(tsY>=t_end-10.0)&(tsY<=t_end)
U_inf_post=float(np.polyfit(tsY[m],ycg[m],1)[0]) if m.sum()>2 else float('nan')
print(f"U_inf_post (last 10t [{t_end-10:.1f},{t_end:.1f}]): {U_inf_post:.5f}")

# (c) post-pinch velocity relaxation: window velocities, exponential tau + ringing
tau=float('nan'); ring=float('nan')
if t_pinch is not None:
    mp=(tsY>t_pinch)&(tsY<=t_end)
    if mp.sum()>4:
        win=[]
        for a in np.arange(t_pinch, t_end, 2.0):
            mm=(tsY>=a)&(tsY<a+2.0)
            if mm.sum()>2: win.append((a+1.0, float(np.polyfit(tsY[mm],ycg[mm],1)[0])))
        wt=np.array([w[0] for w in win]); wu=np.array([w[1] for w in win])
        res=wu-U_inf_post
        # ringing amplitude: max |residual| in the settling window (~1.3 code t after pinch)
        ms=wt<=t_pinch+1.3
        ring=float(np.max(np.abs(res[ms]))) if ms.any() else float(np.max(np.abs(res)))
        # tau from LS on log|residual| over the post-pinch decay (clip tiny values)
        ok=np.abs(res)>1e-6
        if ok.sum()>2:
            tau=float(-1.0/np.polyfit(wt[ok]-t_pinch, np.log(np.abs(res[ok])),1)[0])
        print(f"post-pinch window velocities: {np.round(wu,5).tolist()}")
        print(f"tau (exp relaxation of U-U_inf_post) = {tau:.3f} code t; ringing amp (first 1.3t) = {ring:.5f}")

# (d) M_int_w drift %/10t over the post-pinch rise
if t_pinch is not None:
    mp=(t>=t_pinch)&(t<=t_end)
    if mp.sum()>2:
        p5p=float(abs(np.polyfit(t[mp],Mw[mp],1)[0])*10/Mw[0]*100)
        print(f"P5 post-pinch: |M_int_w slope| = {p5p:.4f}%/10t over [{t_pinch:.1f},{t_end:.1f}]")
    else: p5p=float('nan')
else: p5p=float('nan')

metrics={"rung":NAME,"t_end":t_end,"V0":float(vol[0]),"V_end":float(vol[-1]),
         "M_int_w_rel_drift":float(Mw[-1]/Mw[0]-1),"U_inf_last10t":U_inf,
         "U_window_scatter_last3":float(np.std(sl)) if len(sl)>1 else None,
         "t_dep":float(t_dep) if not np.isnan(t_dep) else None,
         "V_dep":float(V_dep) if not np.isnan(V_dep) else None,
         "We_d":float(We_d),"umax_max":float(umax.max()),
         "min_r0":float(R0.min()),"P5_pct_per_10t":float(p5) if m.sum()>2 else None,
         "h":[float(H[0]),float(H[-1])],"r0":[float(R0[0]),float(R0[-1])],"rmax":[float(RM[0]),float(RM[-1])],
         "slopes_10t":{str(k):v for k,v in slopes.items()},
         "t_pinch":t_pinch,"V_pinch":V_pinch,"U_inf_post":U_inf_post,
         "tau":tau,"ringing_amp":ring,"P5_post_pct_per_10t":p5p}
json.dump(metrics,open(D+'/metrics.json','w'),indent=2)
print("wrote metrics.json + 4 PNGs into", D)
