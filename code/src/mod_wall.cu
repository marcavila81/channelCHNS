/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- C2 KERNEL: wall rows on device (fd_wall_rows from the
//                     y-grid) + the wall Neumann data vector d per-k (the
//                     C-C3/C-C4 UNDIVIDED wall balance, C-D Amendment 2 fix 4;
//                     canvas section 16, pin_c2.md 83fee3ba).
//                     Bit-exact gates: -fmad=false REQUIRED; operation order
//                     mirrors p2c_compact.fd_wall_rows / run_cd.make_step and
//                     CPython complex_mul EXACTLY (explicit a*c-b*d, a*d+b*c).
// NOTE:-------------- deliberately NO #include (same convention as mod_pq.cu):
//                     NY reaches this TU only via -D flags.
// LAUNCH:------------- one thread: single-wavenumber, single-wall-pair.
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
extern "C" __global__ void wall_rows_k(const double* y,const double2* htw,
    double muw0,double muw1,double2 fy0,double2 fyn,double K,int upz,
    double* FDout,double2* dout,double2* tdbg){
  if(threadIdx.x!=0||blockIdx.x!=0) return;
  // ---- fd_wall_rows (init_cfd tail / p2c_compact.fd_wall_rows, verbatim) ----
  double dy1,dy2,c0,b0,a0,c1,b1,a1;
  dy1=y[1]-y[0];            dy2=y[2]-y[0];
  c0=1.0/((dy2/dy1)*(dy2+dy1)); b0=c0*dy2*dy2/(dy1*dy1); a0=-b0-c0;
  dy1=y[NY-2]-y[NY-1];      dy2=y[NY-3]-y[NY-1];
  c1=1.0/((dy2/dy1)*(dy2+dy1)); b1=c1*dy2*dy2/(dy1*dy1); a1=-b1-c1;
  FDout[0]=a0; FDout[1]=b0; FDout[2]=c0;
  FDout[3]=0.0; FDout[4]=0.0; FDout[5]=0.0; FDout[6]=0.0;
  FDout[7]=c1; FDout[8]=b1; FDout[9]=a1;
  // ---- wall data, lower wall: t = ((-1j)*K*muw0)*sum(FD0*ht) ; d0 = t + Fy0
  // sum(she): Python sum = ((0+s0)+s1)+s2, products (r+0j)*(x+yi) via
  // complex_mul: pr = r*x - 0*y ; pi = r*y + 0*x.
  double Sr=0.0,Si=0.0;
  for(int a=0;a<3;a++){
    double r=FDout[a], xr=htw[a].x, xi=htw[a].y;
    double pr=r*xr-0.0*xi, pi=r*xi+0.0*xr;
    Sr=Sr+pr; Si=Si+pi;
  }
  // -1j = (-0.0,-1.0) (CPython negation of 0+1j); left-assoc chain
  // ((-1j)*K)*muw0*S, each step complex_mul: cr=a*c-b*d, ci=a*d+b*c.
  double ar=-0.0,ai=-1.0;
  double cr=ar*K-ai*0.0, ci=ar*0.0+ai*K;          // (-1j)*K
  double er=cr*muw0-ci*0.0, ei=cr*0.0+ci*muw0;    // *muw0
  double fr=er*Sr-ei*Si, fi=er*Si+ei*Sr;          // *sum(she)
  tdbg->x=fr; tdbg->y=fi;
  double fyr=(upz!=0)?0.0:fy0.x, fyi=(upz!=0)?0.0:fy0.y;
  dout[0].x=fr+fyr; dout[0].y=fi+fyi;
  // ---- wall data, upper wall: FD1 = FDout[7..9], htw[3..5], muw1, Fyn ----
  double Sr1=0.0,Si1=0.0;
  for(int a=0;a<3;a++){
    double r=FDout[7+a], xr=htw[3+a].x, xi=htw[3+a].y;
    double pr=r*xr-0.0*xi, pi=r*xi+0.0*xr;
    Sr1=Sr1+pr; Si1=Si1+pi;
  }
  double cr1=ar*K-ai*0.0, ci1=ar*0.0+ai*K;
  double er1=cr1*muw1-ci1*0.0, ei1=cr1*0.0+ci1*muw1;
  double fr1=er1*Sr1-ei1*Si1, fi1=er1*Si1+ei1*Sr1;
  double fyr1=(upz!=0)?0.0:fyn.x, fyi1=(upz!=0)?0.0:fyn.y;
  dout[1].x=fr1+fyr1; dout[1].y=fi1+fyi1;
}
