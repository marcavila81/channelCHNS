/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- C5 GATE TEST: NS predict/correct device chain vs the
//                     frozen replica (c5_golden_dump.txt, run_golden_c5.py
//                     4723b9a3; pin_c5.md; canvas sec 18). Compares, bit-exact:
//        G-C5i  LU1 = band_factor(LH1U,1,1) device factors vs golden (global)
//        G-C5j  LU2 = band_factor(expand(LH2U),2,2) device factors (global)
//        per unit (4): G-C5a MV bits (mv_assem5_k vs golden); G-C5b LUV bits
//        (lu_factor5_k in place on the copy); G-C5c KAPMIN bits (host
//        recompute from the device factors, C1 G-C1b pattern); G-C5d RHS2
//        bits (pack_rhs2_k on the device chain); G-C5e PQY2 bits (k>0);
//        G-C5f UN bits; G-C5g VN bits; G-C5h STRUCT k0 (k=0: vn all +0.0
//        bits AND rhs2[3] = +0.0 bits). 30 gates total.
//        FORCE-OFF convention: FX/FY are zero-VECTOR dump inputs; ALL
//        not-up_zero terms are computed (pin_c5 convention 1).
// BUILD: ----------- nvcc -fmad=false -O2 -DNY=257 -DNX=256 -DNZ=129
//          test_c5_nsv.cu mod_nsvel.cu mod_deriv3.cu mod_wall.cu mod_pq.cu
//          -o test_c5_nsv -I. -arch=<sm of the card>
//         (five TUs; module TUs deliberately include nothing - NY/NX/NZ via
//          -D. SECTION PARSER: every dump boundary consumes TWO token pairs
//          (END + BEGIN) - the C1 v3 lesson. COMPARISON LOOPS: distinct loop
//          variables, no shadowing - the C2 lesson, dry-audit (d). COLUMN
//          COPIES: per-row 16-byte transfers (put_col/get_col) - the C3 v4
//          lesson, dry-audit (e).)
// RUN:   ----------- ./test_c5_nsv < /path/to/c5_golden_dump.txt
// VERDICT:--------- one line per gate per unit + SUMMARY; exit = #fails.
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
#include"head.h"
#include<string.h>
#include<stdlib.h>
#include<math.h>

extern "C" __global__ void lu_factor3_k(double *LU);
extern "C" __global__ void lu_factor5_k(double *LU);
extern "C" __global__ void lhmv3_k(double2*,const double*,const double2*);
extern "C" __global__ void rhmv5_k(double2*,const double*,const double2*);
extern "C" __global__ void solve3_k(double2*,const double*,const double2*);
extern "C" __global__ void solve5_k(double2*,const double*,const double2*);
extern "C" __global__ void ksub_k(double2*,const double2*,const double2*,double);
extern "C" __global__ void wall_rows_k(const double*,const double2*,
    double,double,double2,double2,double,int,double*,double2*,double2*);
extern "C" __global__ void PQ_solve_k(const double*,const double*,
    const double*,const double*,double,const double2*,double2*,double*,double*);
extern "C" __global__ void mv_assem5_k(double*,const double*,const double*,
    const double*,const double*,double,double);
extern "C" __global__ void bsrc_k(double2*,const double2*,const double2*,
    const double2*,const double2*,double,double);
extern "C" __global__ void fqscale_k(double2*,const double2*,const double*);
extern "C" __global__ void divfr_k(double2*,const double2*,const double2*,double);
extern "C" __global__ void pack_rhs2_k(double2*,const double2*,const double2*,double);
extern "C" __global__ void pnscatter_k(double2*,const double2*);
extern "C" __global__ void scale_dt_k(double2*,const double*,const double2*,double);
extern "C" __global__ void busub_k(double2*,const double2*,double);
extern "C" __global__ void bsub_k(double2*,const double2*);
extern "C" __global__ void badd_wz_k(double2*,const double2*);

static unsigned long long tok_hex(){
  int c; while((c=getchar())!=EOF){ if(!(c==' '||c=='\n'||c=='\r'||c=='\t')) break; }
  if(c==EOF) return 0xFFFFFFFFFFFFFFFFull;
  unsigned long long u=0; int n=0;
  while(c!=EOF&&c!=' '&&c!='\n'&&c!='\r'&&c!='\t'){ char s[2]={0,0}; s[0]=(char)c;
    u=(u<<4)|(unsigned long long)strtol(s,NULL,16); n++; c=getchar(); }
  if(c!=EOF) ungetc(c,stdin);
  return u;
}
static double bits2d(){ unsigned long long u=tok_hex(); double d; memcpy(&d,&u,8); return d; }
static long long tok_int(){ int c; while((c=getchar())!=EOF){ if(!(c==' '||c=='\n'||c=='\r'||c=='\t')) break; }
  long long v=0; int sgn=1; if(c=='-'){sgn=-1;c=getchar();}
  while(c!=EOF&&c>='0'&&c<='9'){ v=v*10+(c-'0'); c=getchar(); }
  if(c!=EOF) ungetc(c,stdin); return sgn*v; }

static int cnt_fail=0, cnt_pass=0;
static int cmpd(double a,double b){
  unsigned long long ua,ub; memcpy(&ua,&a,8); memcpy(&ub,&b,8); return ua==ub; }
static int cmp2(double2 a,double2 b){ return cmpd(a.x,b.x)&&cmpd(a.y,b.y); }
static void gate(const char *unit,const char *name,int ok){
  printf("  %-18s %-24s %s\n",unit,name,ok?"PASS":"FAIL");
  if(ok){cnt_pass++;}else{cnt_fail++;}
}
static int cmp2col(double2 *got,double2 *ref){
  for(int q=0;q<NY;q++){
    if(!cmp2(got[q],ref[q])){
      unsigned long long a,b,c,d;
      memcpy(&a,&got[q].x,8); memcpy(&b,&got[q].y,8);
      memcpy(&c,&ref[q].x,8); memcpy(&d,&ref[q].y,8);
      printf("    first mismatch row %d: got %016llx %016llx ref %016llx %016llx\n",
             q,a,b,c,d);
      return 0;
    }
  }
  return 1;
}
static int cmpdvec(double *got,double *ref,long long n){
  for(long long q=0;q<n;q++){
    if(!cmpd(got[q],ref[q])){
      unsigned long long a,b;
      memcpy(&a,&got[q],8); memcpy(&b,&ref[q],8);
      printf("    first mismatch idx %lld: got %016llx ref %016llx\n",q,a,b);
      return 0;
    }
  }
  return 1;
}
static int cmp2vec(double2 *got,double2 *ref,long long n){
  for(long long q=0;q<n;q++){
    if(!cmp2(got[q],ref[q])){
      unsigned long long a,b,c,d;
      memcpy(&a,&got[q].x,8); memcpy(&b,&got[q].y,8);
      memcpy(&c,&ref[q].x,8); memcpy(&d,&ref[q].y,8);
      printf("    first mismatch idx %lld: got %016llx %016llx ref %016llx %016llx\n",
             q,a,b,c,d);
      return 0;
    }
  }
  return 1;
}
// device arrays are NY*S row-major (i*S+k); column k=0 is strided. Per-row
// 16-byte copies (the C3 v4 put_col/get_col discipline, dry-audit (e)).
static void put_col(double2 *dev,const double2 *h){
  for(int i=0;i<NY;i++){ cudaMemcpy(dev+(size_t)i*NX*NZ,h+i,16,cudaMemcpyHostToDevice); } }
static void get_col(double2 *h,const double2 *dev){
  for(int i=0;i<NY;i++){ cudaMemcpy(h+i,dev+(size_t)i*NX*NZ,16,cudaMemcpyDeviceToHost); } }

static void read_band(double *dst,long long n){ for(long long q=0;q<n;q++){dst[q]=bits2d();} }
static void read_cplx(double2 *dst,long long n){ for(long long q=0;q<n;q++){dst[q].x=bits2d();dst[q].y=bits2d();} }

int main(){
  char tag[64], w[64];
  int S=NX*NZ;
  dim3 grid(1,1), blk(1,NY);
  // ---- GLOBAL section ----
  scanf("%63s",tag); scanf("%63s",tag);                 // BEGIN GLOBAL
  scanf("%63s",w); long long ny=tok_int();              // NY
  if(ny!=NY){printf("  FATAL: dump NY=%lld != NY=%d\n",ny,NY);return 2;}
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN Y
  double *Yh=(double*)malloc((size_t)NY*8);
  read_band(Yh,NY);
  scanf("%63s",w); scanf("%63s",w);                     // END Y
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN LH1U
  double *LH1Uh=(double*)malloc((size_t)3*NY*8);
  read_band(LH1Uh,3*NY);
  scanf("%63s",w); scanf("%63s",w);                     // END LH1U
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN RH1U
  double *RH1Uh=(double*)malloc((size_t)5*NY*8);
  read_band(RH1Uh,5*NY);
  scanf("%63s",w); scanf("%63s",w);                     // END RH1U
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN LH2U
  double *LH2Uh=(double*)malloc((size_t)3*NY*8);
  read_band(LH2Uh,3*NY);
  scanf("%63s",w); scanf("%63s",w);                     // END LH2U
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN RH2U
  double *RH2Uh=(double*)malloc((size_t)5*NY*8);
  read_band(RH2Uh,5*NY);
  scanf("%63s",w); scanf("%63s",w);                     // END RH2U
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN LH1P
  double *LH1Ph=(double*)malloc((size_t)3*NY*8);
  read_band(LH1Ph,3*NY);
  scanf("%63s",w); scanf("%63s",w);                     // END LH1P
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN RH1P
  double *RH1Ph=(double*)malloc((size_t)5*NY*8);
  read_band(RH1Ph,5*NY);
  scanf("%63s",w); scanf("%63s",w);                     // END RH1P
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN LU1G
  double *LU1Gh=(double*)malloc((size_t)3*NY*8);
  read_band(LU1Gh,3*NY);
  scanf("%63s",w); scanf("%63s",w);                     // END LU1G
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN LU2G
  double *LU2Gh=(double*)malloc((size_t)5*NY*8);
  read_band(LU2Gh,5*NY);
  scanf("%63s",w); scanf("%63s",w);                     // END LU2G
  scanf("%63s",w); scanf("%63s",w);                     // END GLOBAL

  // ---- GLOBAL device setup: bands + y; factors on COPIES (bands stay
  //      pristine for the apply kernels) ----
  double *y_d,*LH1U_d,*RH1U_d,*LH2U_d,*RH2U_d,*LH1P_d,*RH1P_d;
  double *LU1f_d,*LU2in_d,*LU2f_d;
  cudaMalloc(&y_d,(size_t)NY*8);
  cudaMalloc(&LH1U_d,(size_t)3*NY*8); cudaMalloc(&RH1U_d,(size_t)5*NY*8);
  cudaMalloc(&LH2U_d,(size_t)3*NY*8); cudaMalloc(&RH2U_d,(size_t)5*NY*8);
  cudaMalloc(&LH1P_d,(size_t)3*NY*8); cudaMalloc(&RH1P_d,(size_t)5*NY*8);
  cudaMalloc(&LU1f_d,(size_t)3*NY*8);
  cudaMalloc(&LU2in_d,(size_t)5*NY*8); cudaMalloc(&LU2f_d,(size_t)5*NY*8);
  cudaMemcpy(y_d,Yh,(size_t)NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(LH1U_d,LH1Uh,(size_t)3*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(RH1U_d,RH1Uh,(size_t)5*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(LH2U_d,LH2Uh,(size_t)3*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(RH2U_d,RH2Uh,(size_t)5*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(LH1P_d,LH1Ph,(size_t)3*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(RH1P_d,RH1Ph,(size_t)5*NY*8,cudaMemcpyHostToDevice);
  // G-C5i: LU1 = lu_factor3_k on a COPY of LH1U (in place)
  cudaMemcpy(LU1f_d,LH1Uh,(size_t)3*NY*8,cudaMemcpyHostToDevice);
  lu_factor3_k<<<1,1>>>(LU1f_d);
  // G-C5j: 3->5-slot expansion of LH2U (PURE index shift, 0.0 fill at
  // s=0,4 - the C3 pattern), then lu_factor5_k in place
  double *LH2h5=(double*)malloc((size_t)5*NY*8);
  for(int i=0;i<NY;i++){
    LH2h5[i*5+0]=0.0; LH2h5[i*5+4]=0.0;
    LH2h5[i*5+1]=LH2Uh[i*3+0]; LH2h5[i*5+2]=LH2Uh[i*3+1]; LH2h5[i*5+3]=LH2Uh[i*3+2];
  }
  cudaMemcpy(LU2in_d,LH2h5,(size_t)5*NY*8,cudaMemcpyHostToDevice);
  lu_factor5_k<<<1,1>>>(LU2in_d);
  cudaMemcpy(LU2f_d,LU2in_d,(size_t)5*NY*8,cudaMemcpyDeviceToDevice);
  cudaDeviceSynchronize();
  double *LU1g=(double*)malloc((size_t)3*NY*8);
  cudaMemcpy(LU1g,LU1f_d,(size_t)3*NY*8,cudaMemcpyDeviceToHost);
  gate("GLOBAL","G-C5i LU1 bits",cmpdvec(LU1g,LU1Gh,3*NY));
  double *LU2g=(double*)malloc((size_t)5*NY*8);
  cudaMemcpy(LU2g,LU2f_d,(size_t)5*NY*8,cudaMemcpyDeviceToHost);
  gate("GLOBAL","G-C5j LU2 bits",cmpdvec(LU2g,LU2Gh,5*NY));

  // ---- shared device work arrays (columns, NY*S) + small buffers ----
  double2 *htS,*hyS,*fxS,*fyS,*tmp1,*d2pre,*d2k,*dhyS,*bS,*fqxS,*fqyS,
          *dfqyS,*b2S,*PnS,*dpS,*lPS,*wuS,*buS,*lfxS,*wvS,*bvS,*ldpS,
          *lfyS,*unS,*vnS;
  cudaMalloc(&htS,(size_t)NY*S*16); cudaMalloc(&hyS,(size_t)NY*S*16);
  cudaMalloc(&fxS,(size_t)NY*S*16); cudaMalloc(&fyS,(size_t)NY*S*16);
  cudaMalloc(&tmp1,(size_t)NY*S*16); cudaMalloc(&d2pre,(size_t)NY*S*16);
  cudaMalloc(&d2k,(size_t)NY*S*16); cudaMalloc(&dhyS,(size_t)NY*S*16);
  cudaMalloc(&bS,(size_t)NY*S*16); cudaMalloc(&fqxS,(size_t)NY*S*16);
  cudaMalloc(&fqyS,(size_t)NY*S*16); cudaMalloc(&dfqyS,(size_t)NY*S*16);
  cudaMalloc(&b2S,(size_t)NY*S*16); cudaMalloc(&PnS,(size_t)NY*S*16);
  cudaMalloc(&dpS,(size_t)NY*S*16); cudaMalloc(&lPS,(size_t)NY*S*16);
  cudaMalloc(&wuS,(size_t)NY*S*16); cudaMalloc(&buS,(size_t)NY*S*16);
  cudaMalloc(&lfxS,(size_t)NY*S*16); cudaMalloc(&wvS,(size_t)NY*S*16);
  cudaMalloc(&bvS,(size_t)NY*S*16); cudaMalloc(&ldpS,(size_t)NY*S*16);
  cudaMalloc(&lfyS,(size_t)NY*S*16); cudaMalloc(&unS,(size_t)NY*S*16);
  cudaMalloc(&vnS,(size_t)NY*S*16);
  double *rho_d,*rhoinv_d,*mut_d,*MV_d,*LUV_d,*FD_d;
  double2 *commc_d;
  cudaMalloc(&rho_d,(size_t)NY*8); cudaMalloc(&rhoinv_d,(size_t)NY*8);
  cudaMalloc(&mut_d,(size_t)NY*8); cudaMalloc(&commc_d,(size_t)NY*16);
  cudaMalloc(&MV_d,(size_t)5*NY*8); cudaMalloc(&LUV_d,(size_t)5*NY*8);
  cudaMalloc(&FD_d,(size_t)10*8);
  double2 *rhs2_d,*y2_d,*dout_d,*htw_d,*tdbg_d;
  double *ABdbg_d,*LUdbg_d;
  cudaMalloc(&rhs2_d,(size_t)2*NY*16); cudaMalloc(&y2_d,(size_t)2*NY*16);
  cudaMalloc(&dout_d,(size_t)2*16); cudaMalloc(&htw_d,(size_t)6*16);
  cudaMalloc(&tdbg_d,(size_t)16);
  cudaMalloc(&ABdbg_d,(size_t)2*NY*13*8); cudaMalloc(&LUdbg_d,(size_t)2*NY*13*8);

  double DT=5e-5;                 // run_cd DT literal (same double)
  double g0dt=1.5/DT;             // G0/DT host double (same as Python)

  // ---- UNITS ----
  const char *UNAMES[4]={"bulk_k10000","attached_k10000","bulk_k0_pin","attached_k0_pin"};
  for(int u=0;u<4;u++){
    scanf("%63s",w);                                   // UNIT
    scanf("%63s",w);                                   // name
    if(strcmp(w,UNAMES[u])!=0){printf("  FATAL: unit %s != %s\n",w,UNAMES[u]);return 2;}
    scanf("%63s",w); double Kg=bits2d();               // K
    scanf("%63s",w); double K2g=bits2d();              // K2
    scanf("%63s",w); double muw0=bits2d();             // MUW0
    scanf("%63s",w); double muw1=bits2d();             // MUW1
    scanf("%63s",w); double kapg=bits2d();             // KAPUV
    scanf("%63s",w); double mpvg=bits2d();             // MINPIV
    double RHOg[NY],RHOINVg[NY],MUTg[NY];
    double MVg[5*NY],LUVg[5*NY];
    double2 COMMCh[NY],FXh[NY],FYh[NY],HTh[NY],HYh[NY];
    double2 RHS2g[2*NY],PQY2g[2*NY],UNg[NY],VNg[NY];
    scanf("%63s",w); scanf("%63s",w); read_band(RHOg,NY); scanf("%63s",w); scanf("%63s",w);   // BEGIN/END RHO
    scanf("%63s",w); scanf("%63s",w); read_band(RHOINVg,NY); scanf("%63s",w); scanf("%63s",w);// RHOINV
    scanf("%63s",w); scanf("%63s",w); read_band(MUTg,NY); scanf("%63s",w); scanf("%63s",w);   // MUT
    scanf("%63s",w); scanf("%63s",w); read_band(MVg,5*NY); scanf("%63s",w); scanf("%63s",w);  // MV
    scanf("%63s",w); scanf("%63s",w); read_band(LUVg,5*NY); scanf("%63s",w); scanf("%63s",w); // LUV
    scanf("%63s",w); scanf("%63s",w); read_cplx(COMMCh,NY); scanf("%63s",w); scanf("%63s",w); // COMMC
    scanf("%63s",w); scanf("%63s",w); read_cplx(FXh,NY); scanf("%63s",w); scanf("%63s",w);    // FX
    scanf("%63s",w); scanf("%63s",w); read_cplx(FYh,NY); scanf("%63s",w); scanf("%63s",w);    // FY
    scanf("%63s",w); scanf("%63s",w); read_cplx(HTh,NY); scanf("%63s",w); scanf("%63s",w);    // HT
    scanf("%63s",w); scanf("%63s",w); read_cplx(HYh,NY); scanf("%63s",w); scanf("%63s",w);    // HY
    scanf("%63s",w); scanf("%63s",w); read_cplx(RHS2g,2*NY); scanf("%63s",w); scanf("%63s",w);// RHS2
    scanf("%63s",w); scanf("%63s",w); read_cplx(PQY2g,2*NY); scanf("%63s",w); scanf("%63s",w);// PQY2
    scanf("%63s",w); scanf("%63s",w); read_cplx(UNg,NY); scanf("%63s",w); scanf("%63s",w);    // UN
    scanf("%63s",w); scanf("%63s",w); read_cplx(VNg,NY); scanf("%63s",w); scanf("%63s",w);    // VN
    printf("UNIT %s\n",UNAMES[u]);

    // inputs: columns (put_col discipline) + NY-contiguous fields
    put_col(htS,HTh); put_col(hyS,HYh); put_col(fxS,FXh); put_col(fyS,FYh);
    cudaMemcpy(rho_d,RHOg,(size_t)NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(rhoinv_d,RHOINVg,(size_t)NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(mut_d,MUTg,(size_t)NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(commc_d,COMMCh,(size_t)NY*16,cudaMemcpyHostToDevice);

    // M_v assembly + factor on a copy (in place)
    mv_assem5_k<<<1,1>>>(MV_d,LH2U_d,RH2U_d,rho_d,mut_d,K2g,g0dt);
    cudaMemcpy(LUV_d,MV_d,(size_t)5*NY*8,cudaMemcpyDeviceToDevice);
    lu_factor5_k<<<1,1>>>(LUV_d);
    cudaDeviceSynchronize();
    double MVh[5*NY],LUVh[5*NY];
    cudaMemcpy(MVh,MV_d,(size_t)5*NY*8,cudaMemcpyDeviceToHost);
    cudaMemcpy(LUVh,LUV_d,(size_t)5*NY*8,cudaMemcpyDeviceToHost);
    gate(UNAMES[u],"G-C5a MV bits",cmpdvec(MVh,MVg,5*NY));
    gate(UNAMES[u],"G-C5b LUV bits",cmpdvec(LUVh,LUVg,5*NY));
    // G-C5c: host kappa/minpiv from the DEVICE factors (C1 G-C1b pattern)
    double dm=0.0,dmn=1e300;
    for(int r=0;r<NY;r++){ double a=fabs(LUVh[r*5+2]); if(a>dm)dm=a; if(a<dmn)dmn=a; }
    double kap=dm/dmn, mpv=dmn;
    unsigned long long ka,ga,ma,ha;
    memcpy(&ka,&kap,8); memcpy(&ga,&kapg,8);
    memcpy(&ma,&mpv,8); memcpy(&ha,&mpvg,8);
    gate(UNAMES[u],"G-C5c KAPMIN bits",(ka==ga)&&(ma==ha));

    // ---- device chain (run_cd make_step NS substep, force-off) ----
    // d2khy: rhmv5(RH2)*hy -> solve5(LU2) -> -K2*hy
    rhmv5_k<<<grid,blk>>>(tmp1,RH2U_d,hyS);
    solve5_k<<<1,1>>>(d2pre,LU2f_d,tmp1);
    ksub_k<<<grid,blk>>>(d2k,d2pre,hyS,K2g);
    // dhy: rhmv5(RH1)*hy -> solve3(LU1)
    rhmv5_k<<<grid,blk>>>(tmp1,RH1U_d,hyS);
    solve3_k<<<1,1>>>(dhyS,LU1f_d,tmp1);
    // b = ((1j*K)*ht + dhy)/DT + commc*d2k
    bsrc_k<<<grid,blk>>>(bS,htS,dhyS,d2k,commc_d,Kg,DT);
    // fqx/fqy = F*rhoinv (zero vectors in, terms computed - convention 1)
    fqscale_k<<<grid,blk>>>(fqxS,fxS,rhoinv_d);
    fqscale_k<<<grid,blk>>>(fqyS,fyS,rhoinv_d);
    // dfqy = d1_apply(fqy)
    rhmv5_k<<<grid,blk>>>(tmp1,RH1U_d,fqyS);
    solve3_k<<<1,1>>>(dfqyS,LU1f_d,tmp1);
    // b = b + ((1j*K)*fqx + dfqy)
    divfr_k<<<grid,blk>>>(bS,fqxS,dfqyS,Kg);
    // wall rows d0/d1 + FD (htw gathered host-side from HT; fy0=fyn=0)
    double2 htw[6];
    for(int q=0;q<3;q++){ htw[q]=HTh[q]; htw[3+q]=HTh[NY-3+q]; }
    cudaMemcpy(htw_d,htw,(size_t)6*16,cudaMemcpyHostToDevice);
    wall_rows_k<<<1,1>>>(y_d,htw_d,muw0,muw1,make_double2(0.0,0.0),
                         make_double2(0.0,0.0),Kg,0,FD_d,dout_d,tdbg_d);
    // b2 = lh1_mv(b)  (LH1, NOT LH2)
    lhmv3_k<<<grid,blk>>>(b2S,LH1U_d,bS);
    // rhs2 = pack(b2, d0, d1_), gauge pin at K2==0
    cudaMemset(rhs2_d,0,(size_t)2*NY*16);
    pack_rhs2_k<<<1,1>>>(rhs2_d,b2S,dout_d,K2g);
    // Pn: PQ solve (k>0) or slaved zeros (k=0); scatter to column
    if(K2g!=0.0){
      PQ_solve_k<<<1,1>>>(LH1P_d,RH1P_d,rhoinv_d,FD_d,K2g,rhs2_d,y2_d,
                          ABdbg_d,LUdbg_d);
      pnscatter_k<<<1,1>>>(PnS,y2_d);
    }else{
      cudaMemset(PnS,0,(size_t)NY*S*16);
      cudaMemset(y2_d,0,(size_t)2*NY*16);
    }
    // dp = d1_apply(Pn); lP = lh2_mv(Pn)
    rhmv5_k<<<grid,blk>>>(tmp1,RH1U_d,PnS);
    solve3_k<<<1,1>>>(dpS,LU1f_d,tmp1);
    lhmv3_k<<<grid,blk>>>(lPS,LH2U_d,PnS);
    // wu = rho*ht/DT; bu = lh2_mv(wu) - (1j*K)*lP + lh2_mv(Fx); walls 0
    scale_dt_k<<<grid,blk>>>(wuS,rho_d,htS,DT);
    lhmv3_k<<<grid,blk>>>(buS,LH2U_d,wuS);
    busub_k<<<grid,blk>>>(buS,lPS,Kg);
    lhmv3_k<<<grid,blk>>>(lfxS,LH2U_d,fxS);
    badd_wz_k<<<grid,blk>>>(buS,lfxS);
    // wv = rho*hy/DT; bv = lh2_mv(wv) - ldp + lh2_mv(Fy); walls 0
    scale_dt_k<<<grid,blk>>>(wvS,rho_d,hyS,DT);
    lhmv3_k<<<grid,blk>>>(bvS,LH2U_d,wvS);
    lhmv3_k<<<grid,blk>>>(ldpS,LH2U_d,dpS);
    bsub_k<<<grid,blk>>>(bvS,ldpS);
    lhmv3_k<<<grid,blk>>>(lfyS,LH2U_d,fyS);
    badd_wz_k<<<grid,blk>>>(bvS,lfyS);
    // un = LUv^-1 bu (always); vn = LUv^-1 bv (k>0) or slaved zeros (k=0)
    solve5_k<<<1,1>>>(unS,LUV_d,buS);
    if(K2g!=0.0){
      solve5_k<<<1,1>>>(vnS,LUV_d,bvS);
    }else{
      cudaMemset(vnS,0,(size_t)NY*S*16);
    }
    cudaDeviceSynchronize();

    // ---- readbacks + gates ----
    double2 RHS2h[2*NY],PQY2h[2*NY],UNh[NY],VNh[NY];
    cudaMemcpy(RHS2h,rhs2_d,(size_t)2*NY*16,cudaMemcpyDeviceToHost);
    cudaMemcpy(PQY2h,y2_d,(size_t)2*NY*16,cudaMemcpyDeviceToHost);
    get_col(UNh,unS); get_col(VNh,vnS);
    gate(UNAMES[u],"G-C5d RHS2 bits",cmp2vec(RHS2h,RHS2g,2*NY));
    if(K2g!=0.0){
      gate(UNAMES[u],"G-C5e PQY2 bits",cmp2vec(PQY2h,PQY2g,2*NY));
    }
    gate(UNAMES[u],"G-C5f UN bits",cmp2col(UNh,UNg));
    gate(UNAMES[u],"G-C5g VN bits",cmp2col(VNh,VNg));
    if(K2g==0.0){
      int zall=1;
      for(int q=0;q<NY;q++){
        unsigned long long ax,ay;
        memcpy(&ax,&VNh[q].x,8); memcpy(&ay,&VNh[q].y,8);
        if(ax!=0ull||ay!=0ull){zall=0;break;}
      }
      unsigned long long r3x,r3y;
      memcpy(&r3x,&RHS2h[3].x,8); memcpy(&r3y,&RHS2h[3].y,8);
      gate(UNAMES[u],"G-C5h STRUCT k0",zall&&(r3x==0ull)&&(r3y==0ull));
    }
  }
  printf("SUMMARY pass=%d fail=%d\n",cnt_pass,cnt_fail);
  return cnt_fail;
}
