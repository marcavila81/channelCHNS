/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// mod_fc.cu -- C7 CH->NS capillary coupling kernels (canvas sec 20,
// pin_c7.md frozen pre-code). (k,i)-grid exactly like the certified modules:
// k = blockIdx.x*blockDim.x + threadIdx.x, i = blockIdx.y*blockDim.y +
// threadIdx.y, h = i*NX*NZ + k. Column arrays NY*S row-major; field vectors
// (mu0h, fp2, c0) NY contiguous (k-independent). Complex ops mirror CPython
// _Py_c_prod LITERALLY (sim_c7_kernel.py is the op-order mirror of record).
// NO INCLUDES: NY/NX/NZ via -D.
// Kernels (pin_c7 sec 3 map; consumers are C3/C5-certified, fed NON-ZERO F):
//   phi_k  Dmu = fp2*ct - CN2*d2ct;  Phi = ct*mu0h + c0*Dmu   (per h;
//          d2ct arrives from the C3-certified D2k route: rhmv5_k(RH2U,ct)
//          -> solve5_k(LU2G,.) -> ksub_k(.,ct,K2); the runner lines
//          d2ct = d2_apply(ct); d2ct -= K2*ct are exactly that composition)
//   fx_k   c1 = (-UP + 0j)*(0 + 1j); c2 = c1*K; Fx = c2*Phi   (per h;
//          the runner line Fx = (-UP * 1j * K) * Phi[i], LEFT-ASSOC:
//          ((-UP)*1j)*K, then the full complex product with Phi)
//   fy_k   Fy = (-UP + 0j)*Phiy   (per h; float*complex literal; Phiy
//          arrives from the C3-certified D1 route: rhmv5_k(RH1U,Phi) ->
//          solve3_k(LU1G,.), i.e. d1_apply(Phi))
// Force arms downstream (certified, no new kernels): fqscale_k/divfr_k into
// b; wall_rows_k with COMPLEX fy0/fyn = Fy[0]/Fy[NY-1] (upz flag = 0);
// lhmv3_k velocity arms via badd_wz_k. The k=0 Fx +/-0 bit pattern is
// MEASURED (sim K0 FX BIT AUDIT; gate G-C7n pins the pattern bitwise, value
// exactly zero, never claimed identically zero).
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

// ---- Phi = ct*mu0h + c0*(fp2*ct - CN2*d2ct) (phi_k) ----
extern "C" __global__ void phi_k(double2 *Phi,const double2 *ct,
    const double2 *d2ct,const double *mu0h,const double *fp2,
    const double *c0,double cn2){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  double2 t1;                          // fp2[i]*ct[h]  (float*complex)
  t1.x=fp2[i]*ct[h].x-0.0*ct[h].y;
  t1.y=fp2[i]*ct[h].y+0.0*ct[h].x;
  double2 t2;                          // CN2*d2ct[h]   (float*complex)
  t2.x=cn2*d2ct[h].x-0.0*d2ct[h].y;
  t2.y=cn2*d2ct[h].y+0.0*d2ct[h].x;
  double2 Dm; Dm.x=t1.x-t2.x; Dm.y=t1.y-t2.y;
  double2 t3;                          // ct[h]*mu0h[i] (complex*float)
  t3.x=ct[h].x*mu0h[i]-ct[h].y*0.0;
  t3.y=ct[h].x*0.0+ct[h].y*mu0h[i];
  double2 t4;                          // c0[i]*Dmu     (float*complex)
  t4.x=c0[i]*Dm.x-0.0*Dm.y;
  t4.y=c0[i]*Dm.y+0.0*Dm.x;
  Phi[h].x=t3.x+t4.x; Phi[h].y=t3.y+t4.y;
}

// ---- Fx = ((-UP)*1j)*K * Phi (fx_k; left-assoc coefficient chain) ----
extern "C" __global__ void fx_k(double2 *Fx,const double2 *Phi,
    double up,double K){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  double c1r=(-up)*0.0-0.0*1.0;        // (-UP + 0j)*(0 + 1j)
  double c1i=(-up)*1.0+0.0*0.0;
  double c2r=c1r*K-c1i*0.0;            // c1 * K
  double c2i=c1r*0.0+c1i*K;
  Fx[h].x=c2r*Phi[h].x-c2i*Phi[h].y;   // cprod(c2, Phi)
  Fx[h].y=c2r*Phi[h].y+c2i*Phi[h].x;
}

// ---- Fy = (-UP + 0j)*Phiy (fy_k; float*complex literal) ----
extern "C" __global__ void fy_k(double2 *Fy,const double2 *phiy,double up){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  Fy[h].x=(-up)*phiy[h].x-0.0*phiy[h].y;
  Fy[h].y=(-up)*phiy[h].y+0.0*phiy[h].x;
}
