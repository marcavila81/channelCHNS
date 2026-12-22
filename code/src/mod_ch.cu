/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// mod_ch.cu -- C6 CH two-stage kernels (canvas sec 19, pin_c6.md frozen
// pre-code). (k,i)-grid exactly like the certified modules: k =
// blockIdx.x*blockDim.x + threadIdx.x, i = blockIdx.y*blockDim.y +
// threadIdx.y, h = i*NX*NZ + k. Column arrays NY*S row-major; field vectors
// (c0, dc0, ch_c) NY contiguous (k-independent). Complex ops mirror CPython
// _Py_c_prod / _Py_c_quot LITERALLY (sim_c6_kernel.py is the op-order
// mirror of record). NO INCLUDES: NY/NX/NZ via -D.
// Kernels (pin_c6 sec 3 map):
//   assemth_k  M_th = (fac0 - f1*K2)*LH2 + f1*RH2, uniform 5-slot, FD wall
//              rows band-projected (row 0 = [0,0,FD0,FD1,FD2], row NY-1 =
//              [FD7,FD8,FD9,0,0]); single thread
//   assemch_k  M_ch = (fac_ch0 - K2)*LH2 + RH2 (NO 1.0* coefficient), same
//              wall rows; single thread
//   nc_k       Nc = ((1j*K)*c0)*ut + dc0*vt   (per h; LITERAL (1j*K) first)
//   rc_k       Rc = ((4c - cm)/(3DT) + ch_c*ct) - Nc   (per h; left-assoc)
//   wz_rows_k  rows 0 and NY-1 of a column := (+0.0,+0.0)  (ASSIGNMENT, not
//              the badd_wz add-then-zero pattern; r1/r2 are fresh outputs)
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

// ---- M_th ASSEMBLY (run_cd ch_bands Mth lines, uniform 5-slot output) ----
extern "C" __global__ void assemth_k(double *M,const double *LH2,
    const double *RH2,const double *FD,double k2,double fac0,double f1){
  if(threadIdx.x!=0||blockIdx.x!=0||threadIdx.y!=0||blockIdx.y!=0) return;
  double tth=fac0-f1*k2;
  for(int i=0;i<NY;i++){
    for(int s=0;s<5;s++){
      int c=i-2+s; double lv=0.0,rv=0.0;
      if(c>=0&&c<NY){
        int sl=c-(i-1); if(sl>=0&&sl<3){lv=LH2[i*3+sl];}
        rv=RH2[i*5+s];
      }
      M[i*5+s]=tth*lv+f1*rv;
    }
  }
  // FD wall rows, band-projected (pin_c6 convention 2; FD[3],FD[4] and
  // FD[5],FD[6] drop out of the 5-band - the certified ch_bands semantics)
  M[0*5+0]=0.0; M[0*5+1]=0.0; M[0*5+2]=FD[0]; M[0*5+3]=FD[1]; M[0*5+4]=FD[2];
  M[(NY-1)*5+0]=FD[7]; M[(NY-1)*5+1]=FD[8]; M[(NY-1)*5+2]=FD[9];
  M[(NY-1)*5+3]=0.0; M[(NY-1)*5+4]=0.0;
}

// ---- M_ch ASSEMBLY (run_cd ch_bands Mch lines) ----
extern "C" __global__ void assemch_k(double *M,const double *LH2,
    const double *RH2,const double *FD,double k2,double fac_ch0){
  if(threadIdx.x!=0||blockIdx.x!=0||threadIdx.y!=0||blockIdx.y!=0) return;
  double tch=fac_ch0-k2;
  for(int i=0;i<NY;i++){
    for(int s=0;s<5;s++){
      int c=i-2+s; double lv=0.0,rv=0.0;
      if(c>=0&&c<NY){
        int sl=c-(i-1); if(sl>=0&&sl<3){lv=LH2[i*3+sl];}
        rv=RH2[i*5+s];
      }
      M[i*5+s]=tch*lv+rv;              // the RH2 addend is literal (no 1.0*)
    }
  }
  M[0*5+0]=0.0; M[0*5+1]=0.0; M[0*5+2]=FD[0]; M[0*5+3]=FD[1]; M[0*5+4]=FD[2];
  M[(NY-1)*5+0]=FD[7]; M[(NY-1)*5+1]=FD[8]; M[(NY-1)*5+2]=FD[9];
  M[(NY-1)*5+3]=0.0; M[(NY-1)*5+4]=0.0;
}

// ---- Nc = ((1j*K)*c0)*ut + dc0*vt (nc_k) ----
extern "C" __global__ void nc_k(double2 *out,const double *c0,
    const double *dc0,const double2 *ut,const double2 *vt,double K){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  double2 t1;                          // (1j*K) = cprod((0,1),(K,0)), literal
  t1.x=0.0*K-1.0*0.0;
  t1.y=0.0*0.0+1.0*K;
  double2 t2;                          // *c0[i]  (real scalar)
  t2.x=t1.x*c0[i]-t1.y*0.0;
  t2.y=t1.x*0.0+t1.y*c0[i];
  double2 t3;                          // *ut[h]
  t3.x=t2.x*ut[h].x-t2.y*ut[h].y;
  t3.y=t2.x*ut[h].y+t2.y*ut[h].x;
  double2 t4;                          // cprod((dc0,0), vt[h])
  t4.x=dc0[i]*vt[h].x-0.0*vt[h].y;
  t4.y=dc0[i]*vt[h].y+0.0*vt[h].x;
  out[h].x=t3.x+t4.x; out[h].y=t3.y+t4.y;
}

// ---- Rc = ((4c - cm)/(3DT) + ch_c*ct) - Nc (rc_k; left-assoc) ----
extern "C" __global__ void rc_k(double2 *out,const double2 *c,
    const double2 *cm,const double2 *ct,const double2 *nc,
    const double *ch_c,double dt3){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  double2 t1;                          // cprod((4,0), c)
  t1.x=4.0*c[h].x-0.0*c[h].y;
  t1.y=4.0*c[h].y+0.0*c[h].x;
  double2 t2; t2.x=t1.x-cm[h].x; t2.y=t1.y-cm[h].y;
  double ratio=0.0/dt3; double denom=dt3+ratio*0.0;  // _Py_c_quot, b=(dt3,0)
  double2 t3; t3.x=(t2.x+t2.y*ratio)/denom; t3.y=(t2.y-t2.x*ratio)/denom;
  double2 t4;                          // cprod((ch_c,0), ct)
  t4.x=ch_c[i]*ct[h].x-0.0*ct[h].y;
  t4.y=ch_c[i]*ct[h].y+0.0*ct[h].x;
  double2 t5; t5.x=t3.x+t4.x; t5.y=t3.y+t4.y;
  out[h].x=t5.x-nc[h].x; out[h].y=t5.y-nc[h].y;
}

// ---- rows 0 and NY-1 := (+0.0,+0.0) (wz_rows_k; ASSIGNMENT) ----
extern "C" __global__ void wz_rows_k(double2 *col){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  if(i==0||i==NY-1){ col[h].x=0.0; col[h].y=0.0; }
}
