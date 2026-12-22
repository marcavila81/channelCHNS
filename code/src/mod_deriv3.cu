/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- C3 KERNELS: the deriv/Helmholtz pairs as standalone
//                     applies (canvas section 17, pin_c3.md). Three
//                     primitives per wavenumber k:
//        D1 : x = LH1^-1 (RH1 * f)          (3-slot no-pivot LU, ml=mu=1)
//        D2k: x = LH2^-1 (RH2 * f) - K2*f   (5-slot no-pivot LU, ml=mu=2)
//        LHV: out = LH * v                  (LH-premultiplied rhs, 3-slot;
//                     op order of production mul_LH_k/mul_RH_k, canvas 17.3)
//                     Bit-exact gates: -fmad=false REQUIRED; operation order
//                     mirrors run_cd band_factor/band_solve/lh1_mv/lh2_mv/
//                     rh1_mv/rh2_mv and CPython complex_mul EXACTLY:
//                     float*complex -> (m*x - 0.0*y, m*y + 0.0*x);
//                     complex/float -> _Py_c_quot with b=(d,+0.0):
//                     ratio = 0/d, denom = d + 0*ratio,
//                     real = (sx + sy*ratio)/denom, imag = (sy - sx*ratio)/denom.
// STORAGE:------------ UNIFORM slot layout (pin_c3 amendment 3): slot s of
//                     row i = dense[i][i-ml+s], 0.0 out of range; clamped
//                     reads are exact (out-of-band dense entries stay +0.0
//                     through the factorization: every update touching them
//                     is -m*(+0.0)); the band_factor m!=0 guard is kept.
// NOTE:-------------- deliberately NO #include (same convention as
//                     mod_pq.cu/mod_wall.cu): NY/NX/NZ via -D flags only.
// LAUNCH:------------- lu_factor*_k: ONE thread (sequential k loop);
//                     lhmv3_k/rhmv5_k/ksub_k: (k,i) grid like mul_LH_k;
//                     solve*_k: one thread per k column (sequential i,
//                     production LU-kernel pattern).
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

// ---- CPython float*complex product, componentwise (complex_mul, a=(m,0)) ----
// tx = m*x - 0.0*y ; ty = m*y + 0.0*x  (written inline at each site)

// ---- FACTOR: band_factor(rows, NY, ml, mu), ml=mu=1, in place, 3-slot ----
extern "C" __global__ void lu_factor3_k(double *LU){
  if(threadIdx.x!=0||blockIdx.x!=0) return;
  for(int k=0;k<NY;k++){
    double pivval=LU[k*3+1];
    for(int i=k+1;i<NY&&i<k+2;i++){
      double m=LU[i*3+0]/pivval;
      LU[i*3+0]=m;
      if(m!=0.0){
        for(int j=k+1;j<NY&&j<k+3;j++){
          int si=j-i+1; int sk=j-k+1;
          if(si>=0&&si<3){
            double a=(si>=0&&si<3)?LU[i*3+si]:0.0;
            double b=(sk>=0&&sk<3)?LU[k*3+sk]:0.0;
            LU[i*3+si]=a-m*b;
          }
        }
      }
    }
  }
}

// ---- FACTOR: band_factor(rows, NY, 2, 2), in place, 5-slot ----
extern "C" __global__ void lu_factor5_k(double *LU){
  if(threadIdx.x!=0||blockIdx.x!=0) return;
  for(int k=0;k<NY;k++){
    double pivval=LU[k*5+2];
    for(int i=k+1;i<NY&&i<k+3;i++){
      int sik=k-i+2;
      double m=LU[i*5+sik]/pivval;
      LU[i*5+sik]=m;
      if(m!=0.0){
        for(int j=k+1;j<NY&&j<k+5;j++){
          int si=j-i+2; int sk=j-k+2;
          if(si>=0&&si<5){
            double a=(si>=0&&si<5)?LU[i*5+si]:0.0;
            double b=(sk>=0&&sk<5)?LU[k*5+sk]:0.0;
            LU[i*5+si]=a-m*b;
          }
        }
      }
    }
  }
}

// ---- LH-PREMULTIPLIED RHS: out = LH*v, 3-slot, mul_LH_k op order ----
extern "C" __global__ void lhmv3_k(double2 *out,const double *LH,const double2 *v){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  double ur=0.0,ui=0.0;
  for(int s=0;s<3;s++){
    int c=i-1+s;
    if(c>=0&&c<NY){
      double cr=LH[i*3+s],xr=v[c*NX*NZ+k].x,xi=v[c*NX*NZ+k].y;
      ur+=cr*xr-0.0*xi; ui+=cr*xi+0.0*xr;
    }
  }
  out[h].x=ur; out[h].y=ui;
}

// ---- RH-PREMULTIPLIED RHS: out = RH*v, 5-slot, mul_RH_k op order ----
extern "C" __global__ void rhmv5_k(double2 *out,const double *RH,const double2 *v){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  double ur=0.0,ui=0.0;
  for(int s=0;s<5;s++){
    int c=i-2+s;
    if(c>=0&&c<NY){
      double cr=RH[i*5+s],xr=v[c*NX*NZ+k].x,xi=v[c*NX*NZ+k].y;
      ur+=cr*xr-0.0*xi; ui+=cr*xi+0.0*xr;
    }
  }
  out[h].x=ur; out[h].y=ui;
}

// ---- SOLVE: band_solve(LU, NY, rhs, 1, 1), one thread per k column ----
extern "C" __global__ void solve3_k(double2 *x,const double *LU,const double2 *rhs){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if(k>=NX*NZ){return;}
  double2 b[NY]; double2 xo[NY];
  for(int i=0;i<NY;i++){b[i]=rhs[i*NX*NZ+k];}
  // forward substitution: s -= LU[i][j]*b[j], j = max(0,i-1)..i-1 ascending
  for(int i=1;i<NY;i++){
    double sx=b[i].x,sy=b[i].y;
    for(int j=(i-1<0?0:i-1);j<i;j++){
      int s=j-i+1;
      double m=(s>=0&&s<3)?LU[i*3+s]:0.0;
      double bx=b[j].x,by=b[j].y;
      double tx=m*bx-0.0*by,ty=m*by+0.0*bx;
      sx-=tx; sy-=ty;
    }
    b[i].x=sx; b[i].y=sy;
  }
  // back substitution: s -= LU[i][j]*x[j], j = i+1..i+2 ascending; divide last
  for(int i=NY-1;i>=0;i--){
    double sx=b[i].x,sy=b[i].y;
    for(int j=i+1;j<NY&&j<i+3;j++){
      int s=j-i+1;
      double m=(s>=0&&s<3)?LU[i*3+s]:0.0;
      double bx=xo[j].x,by=xo[j].y;
      double tx=m*bx-0.0*by,ty=m*by+0.0*bx;
      sx-=tx; sy-=ty;
    }
    double d=LU[i*3+1];
    double ratio=0.0/d;
    double denom=d+0.0*ratio;
    xo[i].x=(sx+sy*ratio)/denom;
    xo[i].y=(sy-sx*ratio)/denom;
  }
  for(int i=0;i<NY;i++){x[i*NX*NZ+k]=xo[i];}
}

// ---- SOLVE: band_solve(LU, NY, rhs, 2, 2), one thread per k column ----
extern "C" __global__ void solve5_k(double2 *x,const double *LU,const double2 *rhs){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if(k>=NX*NZ){return;}
  double2 b[NY]; double2 xo[NY];
  for(int i=0;i<NY;i++){b[i]=rhs[i*NX*NZ+k];}
  // forward substitution: s -= LU[i][j]*b[j], j = max(0,i-2)..i-1 ascending
  for(int i=1;i<NY;i++){
    double sx=b[i].x,sy=b[i].y;
    for(int j=(i-2<0?0:i-2);j<i;j++){
      int s=j-i+2;
      double m=(s>=0&&s<5)?LU[i*5+s]:0.0;
      double bx=b[j].x,by=b[j].y;
      double tx=m*bx-0.0*by,ty=m*by+0.0*bx;
      sx-=tx; sy-=ty;
    }
    b[i].x=sx; b[i].y=sy;
  }
  // back substitution: s -= LU[i][j]*x[j], j = i+1..i+4 ascending; divide last
  for(int i=NY-1;i>=0;i--){
    double sx=b[i].x,sy=b[i].y;
    for(int j=i+1;j<NY&&j<i+5;j++){
      int s=j-i+2;
      double m=(s>=0&&s<5)?LU[i*5+s]:0.0;
      double bx=xo[j].x,by=xo[j].y;
      double tx=m*bx-0.0*by,ty=m*by+0.0*bx;
      sx-=tx; sy-=ty;
    }
    double d=LU[i*5+2];
    double ratio=0.0/d;
    double denom=d+0.0*ratio;
    xo[i].x=(sx+sy*ratio)/denom;
    xo[i].y=(sy-sx*ratio)/denom;
  }
  for(int i=0;i<NY;i++){x[i*NX*NZ+k]=xo[i];}
}

// ---- K2 COMPOSITION: out = d2 - K2*f (CPython float*complex then complex sub) --
extern "C" __global__ void ksub_k(double2 *out,const double2 *d2,const double2 *f,
    double K2){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=NX*NZ||i>=NY){return;}
  int h=i*NX*NZ+k;
  double fx=f[h].x,fy=f[h].y;
  double tx=K2*fx-0.0*fy,ty=K2*fy+0.0*fx;
  out[h].x=d2[h].x-tx; out[h].y=d2[h].y-ty;
}
