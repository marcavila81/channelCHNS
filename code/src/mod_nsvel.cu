/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// mod_nsvel.cu -- C5 NS predict/correct kernels (canvas sec 18, pin_c5.md
// frozen pre-code). Single-wavenumber machinery, (k,i)-grid exactly like
// mod_deriv3.cu: k = blockIdx.x*blockDim.x + threadIdx.x,
// i = blockIdx.y*blockDim.y + threadIdx.y, h = i*NX*NZ + k. Column arrays
// are NY*S row-major; field vectors (rho, rhoinv, mu, commc) are NY
// contiguous (k-independent). All complex arithmetic mirrors CPython
// _Py_c_prod / _Py_c_quot LITERALLY (sim_c5_kernel.py is the op-order
// mirror of record; every decomposition below is bit-faithful to it).
// NO INCLUDES: NY/NX/NZ arrive via -D (C1/C2/C3 convention).
// Kernels (pin_c5 sec 3 map):
//   mv_assem5_k  M_v = (g0dt*rho + mu*K2)*LH2 - mu*RH2, uniform 5-slot,
//                wall identity rows; single thread
//   bsrc_k       b = ((1j*K)*ht + dhy)/DT + commc*d2khy   (per h)
//   fqscale_k    fq = F*rhoinv                            (per h)
//   divfr_k      b = b + ((1j*K)*fqx + dfqy)              (per h)
//   pack_rhs2_k  rhs2 pack + gauge pin (K2==0: rhs2[3] = +0.0); single thread
//   pnscatter_k  PnS[i*S] = y2[2i+1]  (test-side plumbing; C8 promotes)
//   scale_dt_k   w = (rho*z)/DT                           (per h)
//   busub_k      bu = bu - (1j*K)*lP                      (per h)
//   bsub_k       bv = bv - ldp   (PLAIN complex sub; ksub_k NOT reused)
//   badd_wz_k    out = out + add; rows 0 and NY-1 = +0.0  (per h)
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

// ---- M_v ASSEMBLY (run_cd make_step Mv lines, uniform 5-slot output) ----
extern "C" __global__ void mv_assem5_k(double *MV,const double *LH2,
    const double *RH2,const double *rho,const double *mu,double K2,
    double g0dt){
  if(threadIdx.x!=0||blockIdx.x!=0||threadIdx.y!=0||blockIdx.y!=0) return;
  for(int i=0;i<NY;i++){
    double t=g0dt*rho[i]+mu[i]*K2;
    for(int s=0;s<5;s++){
      int c=i-2+s; double lv=0.0,rv=0.0;
      if(c>=0&&c<NY){
        int sl=c-(i-1); if(sl>=0&&sl<3){lv=LH2[i*3+sl];}
        rv=RH2[i*5+s];
      }
      MV[i*5+s]=t*lv-mu[i]*rv;
    }
  }
  // wall identity rows (verbatim Mv[0]/Mv[NY-1] reassignment, serialized)
  for(int s=0;s<5;s++){
    MV[0*5+s]=(s==2)?1.0:0.0;
    MV[(NY-1)*5+s]=(s==2)?1.0:0.0;
  }
}

// ---- P-SOURCE b = ((1j*K)*ht + dhy)/DT + commc*d2khy (bsrc_k) ----
extern "C" __global__ void bsrc_k(double2 *b,const double2 *ht,
    const double2 *dhy,const double2 *d2k,const double2 *commc,
    double K,double DT){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  double2 t1;                       // (1j*K) = cprod((0,1),(K,0)) = (+0.0,K)
  t1.x=0.0*ht[h].x-K*ht[h].y;       // cprod((+0.0,K),ht)
  t1.y=0.0*ht[h].y+K*ht[h].x;
  double2 t2; t2.x=t1.x+dhy[h].x; t2.y=t1.y+dhy[h].y;
  double ratio=0.0/DT; double denom=DT+ratio*0.0;   // _Py_c_quot, b=(DT,0)
  double2 t3; t3.x=(t2.x+t2.y*ratio)/denom; t3.y=(t2.y-t2.x*ratio)/denom;
  double2 cm;                       // comm = commc[i]*d2k[h]
  cm.x=commc[i].x*d2k[h].x-commc[i].y*d2k[h].y;
  cm.y=commc[i].x*d2k[h].y+commc[i].y*d2k[h].x;
  b[h].x=t3.x+cm.x; b[h].y=t3.y+cm.y;
}

// ---- FORCE QUOTIENT-FIRST: fq = F*rhoinv (fqscale_k) ----
extern "C" __global__ void fqscale_k(double2 *out,const double2 *F,
    const double *rhoinv){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  double m=rhoinv[i];
  out[h].x=F[h].x*m-F[h].y*0.0;     // cprod((x,y),(m,0)) literal
  out[h].y=F[h].x*0.0+F[h].y*m;
}

// ---- DIVERGENCE: b = b + ((1j*K)*fqx + dfqy) (divfr_k) ----
extern "C" __global__ void divfr_k(double2 *b,const double2 *fqx,
    const double2 *dfqy,double K){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  double2 t;                        // (1j*K)*fqx
  t.x=0.0*fqx[h].x-K*fqx[h].y;
  t.y=0.0*fqx[h].y+K*fqx[h].x;
  double2 t2; t2.x=t.x+dfqy[h].x; t2.y=t.y+dfqy[h].y;
  b[h].x=b[h].x+t2.x; b[h].y=b[h].y+t2.y;
}

// ---- RHS2 PACK + GAUGE PIN (pack_rhs2_k; rhs2 pre-memset +0.0) ----
extern "C" __global__ void pack_rhs2_k(double2 *rhs2,const double2 *b2,
    const double2 *dout,double K2){
  if(threadIdx.x!=0||blockIdx.x!=0||threadIdx.y!=0||blockIdx.y!=0) return;
  for(int i=1;i<NY-1;i++){ rhs2[2*i+1]=b2[i*NX*NZ]; }
  rhs2[1]=dout[0];                  // d0 wall-data slot
  rhs2[2*NY-1]=dout[1];             // d1_ wall-data slot
  if(K2==0.0){ rhs2[3].x=0.0; rhs2[3].y=0.0; }   // gauge pin rhs (verbatim)
}

// ---- Pn SCATTER (odd rows of y2 -> column; test-side plumbing) ----
extern "C" __global__ void pnscatter_k(double2 *PnS,const double2 *y2){
  if(threadIdx.x!=0||blockIdx.x!=0||threadIdx.y!=0||blockIdx.y!=0) return;
  for(int i=0;i<NY;i++){ PnS[i*NX*NZ]=y2[2*i+1]; }
}

// ---- w = (rho*z)/DT (scale_dt_k) ----
extern "C" __global__ void scale_dt_k(double2 *out,const double *rho,
    const double2 *z,double DT){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  double r=rho[i];
  double2 t;                        // cprod((r,0),z)
  t.x=r*z[h].x-0.0*z[h].y;
  t.y=r*z[h].y+0.0*z[h].x;
  double ratio=0.0/DT; double denom=DT+ratio*0.0;   // _Py_c_quot, b=(DT,0)
  out[h].x=(t.x+t.y*ratio)/denom;
  out[h].y=(t.y-t.x*ratio)/denom;
}

// ---- bu = bu - (1j*K)*lP (busub_k) ----
extern "C" __global__ void busub_k(double2 *bu,const double2 *lP,double K){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  double2 t;                        // (1j*K)*lP
  t.x=0.0*lP[h].x-K*lP[h].y;
  t.y=0.0*lP[h].y+K*lP[h].x;
  bu[h].x=bu[h].x-t.x; bu[h].y=bu[h].y-t.y;
}

// ---- bv = bv - ldp (bsub_k: PLAIN complex sub; ksub_k NOT reused) ----
extern "C" __global__ void bsub_k(double2 *bv,const double2 *ldp){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  bv[h].x=bv[h].x-ldp[h].x; bv[h].y=bv[h].y-ldp[h].y;
}

// ---- out = out + add; rows 0 and NY-1 forced +0.0 (badd_wz_k) ----
extern "C" __global__ void badd_wz_k(double2 *out,const double2 *add){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  out[h].x=out[h].x+add[h].x; out[h].y=out[h].y+add[h].y;
  if(i==0||i==NY-1){ out[h].x=0.0; out[h].y=0.0; }
}
