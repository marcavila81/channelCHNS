#include"head.h"
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- k=0 BUDGET METER (measurement only, no math change)
// AUTHOR: ----------- prepared by Vibe for the channelCHNS P2(d) investigation
// DATE:   ----------- 06/12/2026
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// Logs, once per time step, an exact float64 per-term attribution of the
// mass-carrying k=0 (kx=kz=0) mode update, next to the GPU's actual float32
// values, into diag_k0.txt. The k=0 column is closed (per-Fourier-mode solves
// + pointwise spectral assembly), so the per-row k=0 coefficient (element 0
// of each spectral row) plus the 8 wall-BC scalars determine the k=0 update
// exactly; the meter rebuilds the same operators the GPU solves use
// (LU_th_k / LU_ch_k: M_th = fac*LH + f1*RH, M_c = g_c*LH + RH, wall rows =
// FD) in float64 and attributes w^T c_new to each rhs term via a precomputed
// adjoint (validated to 1.4e-15 in the 1D replica, meter_k0.py).
//
// Columns of diag_k0.txt (one row per step):
//   n        : step index (0-based; the row describes the step just done)
//   t        : (n+1)*dt
//   wc_old   : dy-trapezoid-weighted sum of the k=0 coefficient of c (input)
//   B_cdt    : budget share of the c/dt term        (exact f64 adjoint)
//   B_aux2   : budget share of -(1-d_im)/Pe * aux2  (0 when d_im==1)
//   B_Nt     : budget share of the +0.5*3*N_t term
//   B_Np     : budget share of the -0.5*N_{t-1} term
//   B_thb/B_tht : budget share of the th-solve wall data rows (bottom/top)
//   B_chb/B_cht : budget share of the ch-solve wall data rows (bottom/top)
//   wc_exact : sum of the budget shares (pure f64 pipeline from the strips)
//   wc_ref   : f64 reference solve of the ACTUAL GPU rhs strip, mirroring the
//              real roundings (th rounded to f32, c_new rounded to f32)
//   wc_ref_gt: same, but the ch-solve fed with the GPU's th strip
//   wc_gpu   : dy-trapezoid-weighted sum of the k=0 coefficient of c_new (GPU)
//   asmb_max : max |GPU rc strip - f64 recomputation from the term strips|
//   imag_max : max |Im| over the gathered k=0 strips (FFT-rounding witness)
// Derived offline: resid_ch = wc_gpu - wc_ref_gt, resid_th = wc_ref_gt - wc_ref,
// resid_asmb = wc_ref - wc_exact. All wc_* are in coefficient units (the FFT
// normalization is NOT applied); drifts are proportional to the M_int_w ones.
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

/*++++++++++++++++++++++++++++ METER STATE +++++++++++++++++++++++++++++++*/
static double *k0LH=0,*k0RH=0;         // dense compact-D2 pair (from L2_h,R2_h)
static double  k0FD[10];               // FD rows this run actually uses
static double *k0Mth=0,*k0Mc=0;        // k=0 operators (wall rows = FD)
static double *k0MthLU=0,*k0McLU=0;    // LU factors (partial pivoting)
static int    *k0PivT=0,*k0PivC=0;
static double *k0W=0;                  // dy-trapezoid weights
static double *k0V=0,*k0Q=0,*k0S=0;    // adjoint vectors (time-independent)
static double *k0B=0,*k0B2=0,*k0B2g=0,*k0Th=0,*k0Cn=0,*k0Cg=0,*k0Tmp=0,*k0Wrk=0;
static float2 *k0hC=0,*k0hNt=0,*k0hNp=0,*k0hA2=0,*k0hRc=0,*k0hTh=0,*k0hCn=0;
static double k0hRcD[NY];   // f64 k0 rhs as actually fed to the th solve
static float2  k0BCt[4],k0BCn[4];      // th/ch wall BC scalars at t and t-1 (b,t)
static FILE    *k0File=0;
static long    k0Step=0;
static int     k0Pending=0;

/*++++++++++++++++++++++++++++ HELPERS +++++++++++++++++++++++++++++++++*/
// Dense LU factorization with partial pivoting (Doolittle, unit-diagonal L).
static void k0_lu_factor(double *A,int *piv){
  for(int k=0;k<NY;k++){
    int p=k; double mx=fabs(A[k*NY+k]);
    for(int i=k+1;i<NY;i++){ double v=fabs(A[i*NY+k]); if(v>mx){mx=v;p=i;} }
    piv[k]=p;
    if(p!=k){ for(int j=0;j<NY;j++){ double t=A[k*NY+j]; A[k*NY+j]=A[p*NY+j]; A[p*NY+j]=t; } }
    double d=A[k*NY+k];
    if(d==0.0){ fprintf(stderr,"\n ERROR: k0 meter: singular k=0 operator\n"); exit(1); }
    for(int i=k+1;i<NY;i++){
      double m=A[i*NY+k]/d; A[i*NY+k]=m;
      for(int j=k+1;j<NY;j++){ A[i*NY+j]-=m*A[k*NY+j]; }
    }
  }
}
// Solve A x = b given the factorization (PA = LU).
static void k0_lu_solve(const double *A,const int *piv,const double *b,double *x){
  for(int i=0;i<NY;i++){ x[i]=b[i]; }
  for(int k=0;k<NY;k++){ int p=piv[k]; if(p!=k){ double t=x[k]; x[k]=x[p]; x[p]=t; } }
  for(int i=1;i<NY;i++){ double s=x[i]; for(int j=0;j<i;j++){ s-=A[i*NY+j]*x[j]; } x[i]=s; }
  for(int i=NY-1;i>=0;i--){
    double s=x[i]; for(int j=i+1;j<NY;j++){ s-=A[i*NY+j]*x[j]; }
    x[i]=s/A[i*NY+i];
  }
}
// Solve A^T x = b given the same factorization (U^T w=b, L^T z=w, x=P^T z).
static void k0_lu_solve_T(const double *A,const int *piv,const double *b,double *x,double *wrk){
  for(int i=0;i<NY;i++){
    double s=b[i]; for(int j=0;j<i;j++){ s-=A[j*NY+i]*wrk[j]; }
    wrk[i]=s/A[i*NY+i];
  }
  for(int i=NY-1;i>=0;i--){
    double s=wrk[i]; for(int j=i+1;j<NY;j++){ s-=A[j*NY+i]*x[j]; }
    x[i]=s;
  }
  for(int k=NY-1;k>=0;k--){ int p=piv[k]; if(p!=k){ double t=x[k]; x[k]=x[p]; x[p]=t; } }
}
// Gather the k=0 strip of a spectral field (float2 element 0 of each y-row).
static void k0_strip(float2 *dst,const float2 *src){
  cudaError_t e=cudaMemcpy2D(dst,sizeof(float2),src,
    (size_t)NX*(size_t)NZ*sizeof(float2),sizeof(float2),(size_t)NY,
    cudaMemcpyDeviceToHost);
  if(e!=cudaSuccess){
    fprintf(stderr,"\n ERROR: k0 meter: strip gather failed (%s)\n",cudaGetErrorString(e));
    exit(1);
  }
}
static void k0_scalar(float2 *dst,const float2 *BC,long off){
  cudaError_t e=cudaMemcpy(dst,(const void*)(BC+off),sizeof(float2),cudaMemcpyDeviceToHost);
  if(e!=cudaSuccess){
    fprintf(stderr,"\n ERROR: k0 meter: BC gather failed (%s)\n",cudaGetErrorString(e));
    exit(1);
  }
}

/*++++++++++++++++++++++++++++ MAIN FUNCTIONS +++++++++++++++++++++++++++*/
// INIT: expand the banded D2 pair to dense, build the k=0 operators exactly
// as LU_th_k/LU_ch_k do, factor them, precompute the adjoint, open the file.
void k0_meter_init(double *y_h,double *L2_h,double *R2_h,double *FD_h,const char *nme){
  // Allocate
  k0LH =(double *)malloc((size_t)NY*NY*sizeof(double));
  k0RH =(double *)malloc((size_t)NY*NY*sizeof(double));
  k0Mth=(double *)malloc((size_t)NY*NY*sizeof(double));
  k0Mc =(double *)malloc((size_t)NY*NY*sizeof(double));
  k0MthLU=(double *)malloc((size_t)NY*NY*sizeof(double));
  k0McLU =(double *)malloc((size_t)NY*NY*sizeof(double));
  k0PivT=(int *)malloc(NY*sizeof(int));
  k0PivC=(int *)malloc(NY*sizeof(int));
  k0W  =(double *)malloc(NY*sizeof(double));
  k0V  =(double *)malloc(NY*sizeof(double));
  k0Q  =(double *)malloc(NY*sizeof(double));
  k0S  =(double *)malloc(NY*sizeof(double));
  k0B  =(double *)malloc(NY*sizeof(double));
  k0B2 =(double *)malloc(NY*sizeof(double));
  k0B2g=(double *)malloc(NY*sizeof(double));
  k0Th =(double *)malloc(NY*sizeof(double));
  k0Cn =(double *)malloc(NY*sizeof(double));
  k0Cg =(double *)malloc(NY*sizeof(double));
  k0Tmp=(double *)malloc(NY*sizeof(double));
  k0Wrk=(double *)malloc(NY*sizeof(double));
  k0hC =(float2 *)malloc(NY*sizeof(float2));
  k0hNt=(float2 *)malloc(NY*sizeof(float2));
  k0hNp=(float2 *)malloc(NY*sizeof(float2));
  k0hA2=(float2 *)malloc(NY*sizeof(float2));
  k0hRc=(float2 *)malloc(NY*sizeof(float2));
  k0hTh=(float2 *)malloc(NY*sizeof(float2));
  k0hCn=(float2 *)malloc(NY*sizeof(float2));
  if(!k0LH||!k0RH||!k0Mth||!k0Mc||!k0MthLU||!k0McLU||!k0PivT||!k0PivC||!k0W||
     !k0V||!k0Q||!k0S||!k0B||!k0B2||!k0B2g||!k0Th||!k0Cn||!k0Cg||!k0Tmp||!k0Wrk||
     !k0hC||!k0hNt||!k0hNp||!k0hA2||!k0hRc||!k0hTh||!k0hCn){
    fprintf(stderr,"\n ERROR: k0 meter: host allocation failed\n"); exit(1);
  }
  // Expand the banded D2 pair to dense (same index arithmetic as init_cfd)
  for(int i=0;i<NY*NY;i++){ k0LH[i]=0.0; k0RH[i]=0.0; }
  for(int i=0;i<NY;i++){
    int lLH=(i-1>0)?(i-1):0, rLH=(i+1<NY-1)?(i+1):(NY-1);
    int lRH=(i-2>0)?(i-2):0, rRH=(i+2<NY-1)?(i+2):(NY-1);
    int j0LH=lLH-(i-1)+rLH-(i+1)+i-1;
    int j0RH=lRH-(i-2)+rRH-(i+2)+i-2;
    for(int j=0;j<3;j++){ k0LH[i*NY+j0LH+j]=L2_h[i*3+j]; }
    for(int j=0;j<5;j++){ k0RH[i*NY+j0RH+j]=R2_h[i*5+j]; }
  }
  // FD rows actually used by this run (table row or 3-point fallback)
  for(int i=0;i<10;i++){ k0FD[i]=FD_h[i]; }
  // Operators: EXACT same expressions as LU_th_k / LU_ch_k at kx=kz=0
  float g_cf=(-0.5*s_c/float(Cn*Cn));
  double fac_th=-double(d_im/Pe)*(double(g_cf)*double(Cn*Cn)+double(s_c));
  double f1_th = double(d_im/Pe)*double(Cn*Cn);
  double fac_ch =double(g_cf);
  double f1_ch =1.0;
  for(int i=0;i<NY*NY;i++){
    k0Mth[i]=fac_th*k0LH[i]+f1_th*k0RH[i];
    k0Mc [i]=fac_ch *k0LH[i]+f1_ch*k0RH[i];
  }
  for(int M=0;M<2;M++){
    double *A=(M==0)?k0Mth:k0Mc;
    for(int j=0;j<NY;j++){ A[j]=0.0; A[(NY-1)*NY+j]=0.0; }
    for(int j=0;j<5;j++){ A[j]=k0FD[j]; A[(NY-1)*NY+NY-5+j]=k0FD[5+j]; }
  }
  // Factorizations (kept for the per-step reference solves)
  for(int i=0;i<NY*NY;i++){ k0MthLU[i]=k0Mth[i]; k0McLU[i]=k0Mc[i]; }
  k0_lu_factor(k0MthLU,k0PivT);
  k0_lu_factor(k0McLU ,k0PivC);
  // Trapezoid dy weights (same as wdiag_k / wycg_k)
  k0W[0]=0.5*(y_h[1]-y_h[0]); k0W[NY-1]=0.5*(y_h[NY-1]-y_h[NY-2]);
  for(int i=1;i<NY-1;i++){ k0W[i]=0.5*(y_h[i+1]-y_h[i-1]); }
  // Adjoint: v = Mc^-T w; q = Mth^-T (LH^T v~); s = LH_int^T q_int
  k0_lu_solve_T(k0McLU,k0PivC,k0W,k0V,k0Wrk);
  for(int i=0;i<NY;i++){ k0Tmp[i]=0.0; }
  for(int k=0;k<NY;k++){ double vk=k0V[k]; if(k==0||k==NY-1){ continue; }
    for(int m=0;m<NY;m++){ k0Tmp[m]+=k0LH[k*NY+m]*vk; } }
  k0_lu_solve_T(k0MthLU,k0PivT,k0Tmp,k0Q,k0Wrk);
  for(int m=0;m<NY;m++){ k0S[m]=0.0; }
  for(int k=1;k<NY-1;k++){ double qk=k0Q[k];
    for(int m=0;m<NY;m++){ k0S[m]+=k0LH[k*NY+m]*qk; } }
  // Open the output file
  char fn[512]; snprintf(fn,sizeof(fn),"%sdiag_k0.txt",nme);
  k0File=fopen(fn,"w");
  if(!k0File){ fprintf(stderr,"\n ERROR: k0 meter: cannot open %s\n",fn); exit(1); }
  fprintf(k0File,"# k=0 budget meter (measurement only). One row per time step.\n");
  fprintf(k0File,"# cols: n t wc_old B_cdt B_aux2 B_Nt B_Np B_thb B_tht B_chb B_cht"
                " wc_exact wc_ref wc_ref_gt wc_gpu asmb_max imag_max\n");
  fprintf(k0File,"# config: NY=%d dt=%.8g Cn=%g Pe=%g d_im=%g wall rows: %s\n",
          (int)NY,(double)dt,(double)Cn,(double)Pe,(double)d_im,
          (k0FD[3]==0.0&&k0FD[4]==0.0)?"3-POINT FALLBACK (fix INACTIVE)"
                                     :"5-POINT conservation-consistent (fix ACTIVE)");
  fprintf(k0File,"# FD rows: %.15g %.15g %.15g %.15g %.15g %.15g %.15g %.15g %.15g %.15g\n",
          k0FD[0],k0FD[1],k0FD[2],k0FD[3],k0FD[4],
          k0FD[5],k0FD[6],k0FD[7],k0FD[8],k0FD[9]);
  fprintf(k0File,"# phaseA: k=0 rhs assembled in f64 (k0rc) and fed to the th solve\n");
  printf("\n k=0 budget meter: on (per-step, diag_k0.txt; %s wall rows)\n",
         (k0FD[3]==0.0&&k0FD[4]==0.0)?"3-point fallback":"5-point table");
  return;
}

// HOOK A (called at the end of nonlinear(), between rhs assembly and the
// history copy): gather the k=0 strips of the step inputs.
void k0_meter_hookA(float2 *c,float2 *nt,float2 *np,float2 *aux2,float2 *rc,
                    float2 *th_BC,float2 *ch_BC){
  if(!k0File){ return; }
  k0_strip(k0hC ,c);
  k0_strip(k0hNt,nt);
  k0_strip(k0hNp,np);
  k0_strip(k0hA2,aux2);
  k0_strip(k0hRc,rc);
  CHECK_CUDART(cudaMemcpy(k0hRcD,k0rc,NY*sizeof(double),cudaMemcpyDeviceToHost));
  k0_scalar(&k0BCt[0],th_BC,0);       k0_scalar(&k0BCt[1],th_BC,(long)NX*NZ);
  k0_scalar(&k0BCt[2],ch_BC,0);       k0_scalar(&k0BCt[3],ch_BC,(long)NX*NZ);
  k0Pending=1; return;
}

// HOOK B (called in main_int after LU_ch): gather the solves + previous-step
// BC scalars, compute the f64 reference and the adjoint budget, log one row.
void k0_meter_hookB(float2 *th,float2 *cnew,float2 *th_BC,float2 *thn_BC,
                    float2 *ch_BC,float2 *chn_BC){
  if(!k0File||!k0Pending){ return; }
  k0Pending=0;
  k0_strip(k0hTh,th);
  k0_strip(k0hCn,cnew);
  k0_scalar(&k0BCn[0],thn_BC,0);       k0_scalar(&k0BCn[1],thn_BC,(long)NX*NZ);
  k0_scalar(&k0BCn[2],chn_BC,0);      k0_scalar(&k0BCn[3],chn_BC,(long)NX*NZ);
  // f64 views of the strips
  double wc_old=0.0,wc_gpu=0.0,B_cdt=0.0,B_aux2=0.0,B_Nt=0.0,B_Np=0.0;
  double asmb=0.0,imagx=0.0;
  for(int i=0;i<NY;i++){
    double cre=(double)k0hC[i].x,  nte=(double)k0hNt[i].x, npe=(double)k0hNp[i].x;
    double a2e=(double)k0hA2[i].x, are=(double)k0hRc[i].x, cne=(double)k0hCn[i].x;
    wc_old+=k0W[i]*cre; wc_gpu+=k0W[i]*cne;
    B_cdt+=k0S[i]*(cre/(double)dt);
    B_aux2+=k0S[i]*(-(1.0-(double)d_im)/(double)Pe*a2e);
    B_Nt+=k0S[i]*(1.5*nte);
    B_Np+=k0S[i]*(-0.5*npe);
    double rcheck=cre/(double)dt-(1.0-(double)d_im)/(double)Pe*a2e
                  +1.5*nte-0.5*npe;
    double d=fabs(are-rcheck); if(d>asmb){ asmb=d; }
    double im=fabs((double)k0hRc[i].y); if(im>imagx){ imagx=im; }
    im=fabs((double)k0hCn[i].y);        if(im>imagx){ imagx=im; }
    im=fabs((double)k0hTh[i].y);        if(im>imagx){ imagx=im; }
  }
  // Reference th solve from the ACTUAL GPU rhs strip (real BC extrapolation,
  // same double arithmetic as write_bconCH_k), th rounded to f32 (db2flbuffer)
  for(int i=0;i<NY;i++){
    double s=0.0; for(int m=0;m<NY;m++){ s+=k0LH[i*NY+m]*k0hRcD[m]; }
    k0B[i]=s;
  }
  k0B[0]    =0.5*(3.0*(double)k0BCt[0].x-(double)k0BCn[0].x);
  k0B[NY-1] =0.5*(3.0*(double)k0BCt[1].x-(double)k0BCn[1].x);
  k0_lu_solve(k0MthLU,k0PivT,k0B,k0Th);
  for(int i=0;i<NY;i++){ k0Wrk[i]=(double)((float)k0Th[i]); }   // db2flbuffer(th)
  for(int i=0;i<NY;i++){
    double s=0.0; for(int m=0;m<NY;m++){ s+=k0LH[i*NY+m]*k0Wrk[m]; }
    k0B2[i]=s;
  }
  k0B2[0]   =0.5*(3.0*(double)k0BCt[2].x-(double)k0BCn[2].x);
  k0B2[NY-1]=0.5*(3.0*(double)k0BCt[3].x-(double)k0BCn[3].x);
  k0_lu_solve(k0McLU,k0PivC,k0B2,k0Cn);
  double wc_ref=0.0;
  for(int i=0;i<NY;i++){ wc_ref+=k0W[i]*(double)((float)k0Cn[i]); } // db2flbuffer(c)
  // ch-stage reference fed with the GPU's th strip
  for(int i=0;i<NY;i++){
    double s=0.0; for(int m=0;m<NY;m++){ s+=k0LH[i*NY+m]*(double)k0hTh[m].x; }
    k0B2g[i]=s;
  }
  k0B2g[0]   =k0B2[0];  k0B2g[NY-1]=k0B2[NY-1];
  k0_lu_solve(k0McLU,k0PivC,k0B2g,k0Cg);
  double wc_ref_gt=0.0;
  for(int i=0;i<NY;i++){ wc_ref_gt+=k0W[i]*(double)((float)k0Cg[i]); }
  // Budget shares of the wall-data rows
  double B_thb=k0Q[0]*k0B[0],     B_tht=k0Q[NY-1]*k0B[NY-1];
  double B_chb=k0V[0]*k0B2[0],   B_cht=k0V[NY-1]*k0B2[NY-1];
  double wc_exact=B_cdt+B_aux2+B_Nt+B_Np+B_thb+B_tht+B_chb+B_cht;
  // Log
  double t=(double)(k0Step+1)*(double)dt;
  fprintf(k0File,"%ld %.8e %.13e %.13e %.13e %.13e %.13e %.13e %.13e %.13e %.13e"
                " %.13e %.13e %.13e %.13e %.6e %.6e\n",
          k0Step,t,wc_old,B_cdt,B_aux2,B_Nt,B_Np,B_thb,B_tht,B_chb,B_cht,
          wc_exact,wc_ref,wc_ref_gt,wc_gpu,asmb,imagx);
  k0Step++;
  return;
}

// DESTROY
void k0_meter_destroy(void){
  if(k0File){ fclose(k0File); k0File=0; }
  free(k0LH); free(k0RH); free(k0Mth); free(k0Mc); free(k0MthLU); free(k0McLU);
  free(k0PivT); free(k0PivC); free(k0W); free(k0V); free(k0Q); free(k0S);
  free(k0B); free(k0B2); free(k0B2g); free(k0Th); free(k0Cn); free(k0Cg);
  free(k0Tmp); free(k0Wrk);
  free(k0hC); free(k0hNt); free(k0hNp); free(k0hA2); free(k0hRc); free(k0hTh);
  free(k0hCn); return;
}
