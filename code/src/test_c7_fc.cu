/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- C7 GATE TEST: CH->NS capillary coupling, force-on,
//                     device chain vs the frozen replica (c7_golden_dump.txt,
//                     run_golden_c7.py debe20c0; pin_c7.md; canvas sec 20).
//                     Compares, bit-exact:
//        GLOBAL (2): G-C7p LU1 bits (lu_factor3_k on the LH1U copy vs the
//        dumped LU1G; C5 G-C5i re-certification); G-C7q LU2 bits
//        (3->5-slot expansion + lu_factor5_k vs dumped LU2G; G-C5j pattern).
//        per unit (13): G-C7a PHI bits (d2ct via the C3-certified D2k route
//        rhmv5->solve5->ksub, then phi_k); G-C7b FX bits (fx_k, left-assoc
//        ((-UP)*1j)*K coefficient chain); G-C7c FY bits (D1 route rhmv5->
//        solve3, then fy_k); G-C7d NC; G-C7e RC; G-C7f R1 (post-wall-zero);
//        G-C7g TH; G-C7h R2 (post-wall-zero); G-C7i CN1 (C6-certified chain
//        re-run on the same inputs); G-C7j RHS2 bits (full NS rhs assembly
//        through the C5-certified consumers fed NON-ZERO F: bsrc, fqscale,
//        divfr, wall_rows_k with COMPLEX fy0/fyn = device Fy ends, upz=0,
//        pack_rhs2); G-C7k PQY2 bits (PQ_solve_k route; k=0: slaved zeros);
//        G-C7l UN bits; G-C7m VN bits (k=0: slaved zeros).
//        G-C7n STRUCT k0 (k=0 units): FX value exactly 0.0 at every row
//        (the 1j*0 coefficient kills the VALUE) AND FX bits bit-equal to the
//        golden (the MEASURED +/-0 pattern pinned bitwise - sim K0 FX BIT
//        AUDIT: classes (+0.0,-0.0)/( -0.0,+0.0); never claimed identically
//        zero-bit). 58 gates total (56 unit + 2 global).
// BUILD: ----------- nvcc -fmad=false -O2 -DNY=257 -DNX=256 -DNZ=129
//          test_c7_fc.cu mod_fc.cu mod_ch.cu mod_nsvel.cu mod_deriv3.cu
//          mod_wall.cu mod_pq.cu -o test_c7_fc -I. -arch=<sm of the card>
//         (SEVEN TUs; module TUs deliberately include nothing - NY/NX/NZ via
//          -D. SECTION PARSER: two token pairs per boundary. COMPARISON
//          LOOPS: distinct variables, no shadowing. COLUMN COPIES: per-row
//          16-byte transfers, put_col/get_col - the C3 v4 lesson. DEVICE
//          DECLARATIONS BEFORE THE GLOBAL FD BLOCK - the C6 v1 lesson,
//          decl_order_check.py enforced from the first write.)
// RUN:   ----------- ./test_c7_fc < /path/to/c7_golden_dump.txt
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
extern "C" __global__ void nc_k(double2*,const double*,const double*,
    const double2*,const double2*,double);
extern "C" __global__ void rc_k(double2*,const double2*,const double2*,
    const double2*,const double2*,const double*,double);
extern "C" __global__ void wz_rows_k(double2*);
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
extern "C" __global__ void phi_k(double2*,const double2*,const double2*,
    const double*,const double*,const double*,double);
extern "C" __global__ void fx_k(double2*,const double2*,double,double);
extern "C" __global__ void fy_k(double2*,const double2*,double);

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
  // ---- GLOBAL ----
  scanf("%63s",tag); scanf("%63s",tag);                 // BEGIN GLOBAL
  scanf("%63s",w); long long ny=tok_int();              // NY
  if(ny!=NY){printf("  FATAL: dump NY=%lld != NY=%d\n",ny,NY);return 2;}
  scanf("%63s",w); double UPg=bits2d();                 // UP
  scanf("%63s",w); double CN2g=bits2d();                // CN2
  scanf("%63s",w); double fac_th0=bits2d();             // FAC_TH0
  scanf("%63s",w); double f1_th=bits2d();               // F1_TH
  scanf("%63s",w); double fac_ch0=bits2d();             // FAC_CH0
  (void)fac_th0; (void)f1_th; (void)fac_ch0;            // C6-certified assemblies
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
  double *LU1f_d,*LU2in_d,*LU2f_d,*FD_d;
  cudaMalloc(&y_d,(size_t)NY*8);
  cudaMalloc(&LH1U_d,(size_t)3*NY*8); cudaMalloc(&RH1U_d,(size_t)5*NY*8);
  cudaMalloc(&LH2U_d,(size_t)3*NY*8); cudaMalloc(&RH2U_d,(size_t)5*NY*8);
  cudaMalloc(&LH1P_d,(size_t)3*NY*8); cudaMalloc(&RH1P_d,(size_t)5*NY*8);
  cudaMalloc(&LU1f_d,(size_t)3*NY*8);
  cudaMalloc(&LU2in_d,(size_t)5*NY*8); cudaMalloc(&LU2f_d,(size_t)5*NY*8);
  cudaMalloc(&FD_d,(size_t)10*8);
  cudaMemcpy(y_d,Yh,(size_t)NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(LH1U_d,LH1Uh,(size_t)3*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(RH1U_d,RH1Uh,(size_t)5*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(LH2U_d,LH2Uh,(size_t)3*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(RH2U_d,RH2Uh,(size_t)5*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(LH1P_d,LH1Ph,(size_t)3*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(RH1P_d,RH1Ph,(size_t)5*NY*8,cudaMemcpyHostToDevice);
  // G-C7p: LU1 = lu_factor3_k on a COPY of LH1U (in place)
  cudaMemcpy(LU1f_d,LH1Uh,(size_t)3*NY*8,cudaMemcpyHostToDevice);
  lu_factor3_k<<<1,1>>>(LU1f_d);
  // G-C7q: 3->5-slot expansion of LH2U (PURE index shift, 0.0 fill at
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
  gate("GLOBAL","G-C7p LU1 bits",cmpdvec(LU1g,LU1Gh,3*NY));
  double *LU2g=(double*)malloc((size_t)5*NY*8);
  cudaMemcpy(LU2g,LU2f_d,(size_t)5*NY*8,cudaMemcpyDeviceToHost);
  gate("GLOBAL","G-C7q LU2 bits",cmpdvec(LU2g,LU2Gh,5*NY));

  // ---- shared device work arrays (columns, NY*S) + small buffers ----
  double2 *ctS,*utS,*vtS,*cS,*cmS,*htS,*hyS;
  double2 *commc_d;   // NY-CONTIGUOUS (bsrc_k indexes commc[i]; the C5 layout)
  double2 *d2ctS,*PhiS,*FxS,*FyS,*PhiyS;
  double2 *ncS,*rcS,*r1S,*thS,*r2S,*cn1S,*tmp1;
  double2 *d2pre,*d2k,*dhyS,*bS,*fqxS,*fqyS,*dfqyS,*b2S,*PnS,*dpS,*lPS;
  double2 *wuS,*buS,*lfxS,*wvS,*bvS,*ldpS,*lfyS,*unS,*vnS;
  cudaMalloc(&ctS,(size_t)NY*S*16); cudaMalloc(&utS,(size_t)NY*S*16);
  cudaMalloc(&vtS,(size_t)NY*S*16); cudaMalloc(&cS,(size_t)NY*S*16);
  cudaMalloc(&cmS,(size_t)NY*S*16); cudaMalloc(&htS,(size_t)NY*S*16);
  cudaMalloc(&hyS,(size_t)NY*S*16);
  cudaMalloc(&commc_d,(size_t)NY*16);
  cudaMalloc(&d2ctS,(size_t)NY*S*16); cudaMalloc(&PhiS,(size_t)NY*S*16);
  cudaMalloc(&FxS,(size_t)NY*S*16); cudaMalloc(&FyS,(size_t)NY*S*16);
  cudaMalloc(&PhiyS,(size_t)NY*S*16);
  cudaMalloc(&ncS,(size_t)NY*S*16); cudaMalloc(&rcS,(size_t)NY*S*16);
  cudaMalloc(&r1S,(size_t)NY*S*16); cudaMalloc(&thS,(size_t)NY*S*16);
  cudaMalloc(&r2S,(size_t)NY*S*16); cudaMalloc(&cn1S,(size_t)NY*S*16);
  cudaMalloc(&tmp1,(size_t)NY*S*16);
  cudaMalloc(&d2pre,(size_t)NY*S*16); cudaMalloc(&d2k,(size_t)NY*S*16);
  cudaMalloc(&dhyS,(size_t)NY*S*16); cudaMalloc(&bS,(size_t)NY*S*16);
  cudaMalloc(&fqxS,(size_t)NY*S*16); cudaMalloc(&fqyS,(size_t)NY*S*16);
  cudaMalloc(&dfqyS,(size_t)NY*S*16); cudaMalloc(&b2S,(size_t)NY*S*16);
  cudaMalloc(&PnS,(size_t)NY*S*16); cudaMalloc(&dpS,(size_t)NY*S*16);
  cudaMalloc(&lPS,(size_t)NY*S*16);
  cudaMalloc(&wuS,(size_t)NY*S*16); cudaMalloc(&buS,(size_t)NY*S*16);
  cudaMalloc(&lfxS,(size_t)NY*S*16); cudaMalloc(&wvS,(size_t)NY*S*16);
  cudaMalloc(&bvS,(size_t)NY*S*16); cudaMalloc(&ldpS,(size_t)NY*S*16);
  cudaMalloc(&lfyS,(size_t)NY*S*16); cudaMalloc(&unS,(size_t)NY*S*16);
  cudaMalloc(&vnS,(size_t)NY*S*16);
  double *c0_d,*dc0_d,*chc_d,*mu0h_d,*fp2_d,*rho_d,*rhoinv_d;
  double *LUTH_d,*LUCH_d,*LUV_d;
  cudaMalloc(&c0_d,(size_t)NY*8); cudaMalloc(&dc0_d,(size_t)NY*8);
  cudaMalloc(&chc_d,(size_t)NY*8); cudaMalloc(&mu0h_d,(size_t)NY*8);
  cudaMalloc(&fp2_d,(size_t)NY*8);
  cudaMalloc(&rho_d,(size_t)NY*8); cudaMalloc(&rhoinv_d,(size_t)NY*8);
  cudaMalloc(&LUTH_d,(size_t)5*NY*8); cudaMalloc(&LUCH_d,(size_t)5*NY*8);
  cudaMalloc(&LUV_d,(size_t)5*NY*8);
  double2 *rhs2_d,*y2_d,*dout_d,*htw_d,*tdbg_d;
  double *ABdbg_d,*LUdbg_d;
  cudaMalloc(&rhs2_d,(size_t)2*NY*16); cudaMalloc(&y2_d,(size_t)2*NY*16);
  cudaMalloc(&dout_d,(size_t)2*16); cudaMalloc(&htw_d,(size_t)6*16);
  cudaMalloc(&tdbg_d,(size_t)16);
  cudaMalloc(&ABdbg_d,(size_t)2*NY*13*8); cudaMalloc(&LUdbg_d,(size_t)2*NY*13*8);

  // FD ONCE, globally (sim mirror: fd_wall_rows(Y) is y-geometry only;
  // FDout in wall_rows_k depends only on y - htw/muw feed dout, unused here)
  cudaMemset(htw_d,0,(size_t)6*16);
  wall_rows_k<<<1,1>>>(y_d,htw_d,0.0,0.0,make_double2(0.0,0.0),
                       make_double2(0.0,0.0),0.0,0,FD_d,dout_d,tdbg_d);
  cudaDeviceSynchronize();

  double DT=5e-5;
  double DT3=3.0*DT;                  // run_cd 3.0*DT literal (same double)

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
    scanf("%63s",w); double kapth=bits2d();            // KAPTH
    scanf("%63s",w); double minth=bits2d();            // MINTH
    scanf("%63s",w); double kapch=bits2d();            // KAPCH
    scanf("%63s",w); double minch=bits2d();            // MINCH
    (void)kapg; (void)mpvg; (void)kapth; (void)minth; (void)kapch; (void)minch;
    double C0h[NY],DC0h[NY],CHCh[NY],MU0Hh[NY],FP2h[NY],RHOg[NY],RHOINVg[NY],MUTh[NY];
    double MTHg[5*NY],MCHg[5*NY],LUTHg[5*NY],LUCHg[5*NY],MVg[5*NY],LUVg[5*NY];
    double2 CTh[NY],UTh[NY],VTh[NY],Ch[NY],CMh[NY],HTh[NY],HYh[NY],COMMCh[NY];
    double2 PHYIg[NY],FXh[NY],FYh[NY];
    double2 NCg[NY],RCg[NY],R1g[NY],THg[NY],R2g[NY],CN1g[NY],UNg[NY],VNg[NY];
    double2 RHS2g[2*NY],PQY2g[2*NY];
    scanf("%63s",w); scanf("%63s",w); read_band(RHOg,NY); scanf("%63s",w); scanf("%63s",w);    // RHO
    scanf("%63s",w); scanf("%63s",w); read_band(RHOINVg,NY); scanf("%63s",w); scanf("%63s",w); // RHOINV
    scanf("%63s",w); scanf("%63s",w); read_band(MUTh,NY); scanf("%63s",w); scanf("%63s",w);    // MUT
    scanf("%63s",w); scanf("%63s",w); read_band(MU0Hh,NY); scanf("%63s",w); scanf("%63s",w);   // MU0H
    scanf("%63s",w); scanf("%63s",w); read_band(FP2h,NY); scanf("%63s",w); scanf("%63s",w);    // FP2
    scanf("%63s",w); scanf("%63s",w); read_band(C0h,NY); scanf("%63s",w); scanf("%63s",w);     // C0
    scanf("%63s",w); scanf("%63s",w); read_band(DC0h,NY); scanf("%63s",w); scanf("%63s",w);    // DC0
    scanf("%63s",w); scanf("%63s",w); read_band(CHCh,NY); scanf("%63s",w); scanf("%63s",w);    // CH_C
    scanf("%63s",w); scanf("%63s",w); read_band(MVg,5*NY); scanf("%63s",w); scanf("%63s",w);   // MV
    scanf("%63s",w); scanf("%63s",w); read_band(LUVg,5*NY); scanf("%63s",w); scanf("%63s",w);  // LUV
    scanf("%63s",w); scanf("%63s",w); read_band(MTHg,5*NY); scanf("%63s",w); scanf("%63s",w);  // MTH
    scanf("%63s",w); scanf("%63s",w); read_band(MCHg,5*NY); scanf("%63s",w); scanf("%63s",w);  // MCH
    scanf("%63s",w); scanf("%63s",w); read_band(LUTHg,5*NY); scanf("%63s",w); scanf("%63s",w); // LUTH
    scanf("%63s",w); scanf("%63s",w); read_band(LUCHg,5*NY); scanf("%63s",w); scanf("%63s",w); // LUCH
    scanf("%63s",w); scanf("%63s",w); read_cplx(COMMCh,NY); scanf("%63s",w); scanf("%63s",w);  // COMMC
    scanf("%63s",w); scanf("%63s",w); read_cplx(HTh,NY); scanf("%63s",w); scanf("%63s",w);     // HT
    scanf("%63s",w); scanf("%63s",w); read_cplx(HYh,NY); scanf("%63s",w); scanf("%63s",w);     // HY
    scanf("%63s",w); scanf("%63s",w); read_cplx(CTh,NY); scanf("%63s",w); scanf("%63s",w);     // CT
    scanf("%63s",w); scanf("%63s",w); read_cplx(UTh,NY); scanf("%63s",w); scanf("%63s",w);     // UT
    scanf("%63s",w); scanf("%63s",w); read_cplx(VTh,NY); scanf("%63s",w); scanf("%63s",w);     // VT
    scanf("%63s",w); scanf("%63s",w); read_cplx(Ch,NY); scanf("%63s",w); scanf("%63s",w);      // C
    scanf("%63s",w); scanf("%63s",w); read_cplx(CMh,NY); scanf("%63s",w); scanf("%63s",w);     // CM
    scanf("%63s",w); scanf("%63s",w); read_cplx(PHYIg,NY); scanf("%63s",w); scanf("%63s",w);   // PHI
    scanf("%63s",w); scanf("%63s",w); read_cplx(FXh,NY); scanf("%63s",w); scanf("%63s",w);     // FX
    scanf("%63s",w); scanf("%63s",w); read_cplx(FYh,NY); scanf("%63s",w); scanf("%63s",w);     // FY
    scanf("%63s",w); scanf("%63s",w); read_cplx(NCg,NY); scanf("%63s",w); scanf("%63s",w);     // NC
    scanf("%63s",w); scanf("%63s",w); read_cplx(RCg,NY); scanf("%63s",w); scanf("%63s",w);     // RC
    scanf("%63s",w); scanf("%63s",w); read_cplx(R1g,NY); scanf("%63s",w); scanf("%63s",w);     // R1
    scanf("%63s",w); scanf("%63s",w); read_cplx(THg,NY); scanf("%63s",w); scanf("%63s",w);     // TH
    scanf("%63s",w); scanf("%63s",w); read_cplx(R2g,NY); scanf("%63s",w); scanf("%63s",w);     // R2
    scanf("%63s",w); scanf("%63s",w); read_cplx(CN1g,NY); scanf("%63s",w); scanf("%63s",w);    // CN1
    scanf("%63s",w); scanf("%63s",w); read_cplx(RHS2g,2*NY); scanf("%63s",w); scanf("%63s",w); // RHS2
    scanf("%63s",w); scanf("%63s",w); read_cplx(PQY2g,2*NY); scanf("%63s",w); scanf("%63s",w); // PQY2
    scanf("%63s",w); scanf("%63s",w); read_cplx(UNg,NY); scanf("%63s",w); scanf("%63s",w);     // UN
    scanf("%63s",w); scanf("%63s",w); read_cplx(VNg,NY); scanf("%63s",w); scanf("%63s",w);     // VN
    (void)MUTh;                                 // dumped for completeness (C5-certified Mv assembly)
    (void)MTHg; (void)MCHg; (void)MVg;         // C6/C5-certified assemblies
    printf("UNIT %s\n",UNAMES[u]);

    // inputs: columns (put_col discipline) + NY-contiguous fields
    put_col(ctS,CTh); put_col(utS,UTh); put_col(vtS,VTh);
    put_col(cS,Ch); put_col(cmS,CMh); put_col(htS,HTh); put_col(hyS,HYh);
    cudaMemcpy(commc_d,COMMCh,(size_t)NY*16,cudaMemcpyHostToDevice);
    cudaMemcpy(c0_d,C0h,(size_t)NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(dc0_d,DC0h,(size_t)NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(chc_d,CHCh,(size_t)NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(mu0h_d,MU0Hh,(size_t)NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(fp2_d,FP2h,(size_t)NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(rho_d,RHOg,(size_t)NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(rhoinv_d,RHOINVg,(size_t)NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(LUTH_d,LUTHg,(size_t)5*NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(LUCH_d,LUCHg,(size_t)5*NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(LUV_d,LUVg,(size_t)5*NY*8,cudaMemcpyHostToDevice);

    // ---- coupling generation (canvas sec 20, verbatim runner order) ----
    // d2ct: rhmv5(RH2)*ct -> solve5(LU2) -> -K2*ct   (C3-certified D2k route)
    rhmv5_k<<<grid,blk>>>(tmp1,RH2U_d,ctS);
    solve5_k<<<1,1>>>(d2pre,LU2f_d,tmp1);
    ksub_k<<<grid,blk>>>(d2ctS,d2pre,ctS,K2g);
    // Phi = ct*mu0h + c0*(fp2*ct - CN2*d2ct)          (NEW phi_k)
    phi_k<<<grid,blk>>>(PhiS,ctS,d2ctS,mu0h_d,fp2_d,c0_d,CN2g);
    // Fx = ((-UP)*1j)*K * Phi                          (NEW fx_k)
    fx_k<<<grid,blk>>>(FxS,PhiS,UPg,Kg);
    // Phiy = d1_apply(Phi) = solve3(LU1, rhmv5(RH1)*Phi); Fy = (-UP)*Phiy
    rhmv5_k<<<grid,blk>>>(tmp1,RH1U_d,PhiS);
    solve3_k<<<1,1>>>(PhiyS,LU1f_d,tmp1);
    fy_k<<<grid,blk>>>(FyS,PhiyS,UPg);
    cudaDeviceSynchronize();
    double2 PHIh[NY],FXh_d[NY],FYh_d[NY];
    get_col(PHIh,PhiS); get_col(FXh_d,FxS); get_col(FYh_d,FyS);
    gate(UNAMES[u],"G-C7a PHI bits",cmp2col(PHIh,PHYIg));
    gate(UNAMES[u],"G-C7b FX bits",cmp2col(FXh_d,FXh));
    gate(UNAMES[u],"G-C7c FY bits",cmp2col(FYh_d,FYh));

    // ---- CH chain (C6-certified launches, same inputs) ----
    nc_k<<<grid,blk>>>(ncS,c0_d,dc0_d,utS,vtS,Kg);
    rc_k<<<grid,blk>>>(rcS,cS,cmS,ctS,ncS,chc_d,DT3);
    lhmv3_k<<<grid,blk>>>(r1S,LH2U_d,rcS);
    wz_rows_k<<<grid,blk>>>(r1S);
    solve5_k<<<1,1>>>(thS,LUTH_d,r1S);
    lhmv3_k<<<grid,blk>>>(r2S,LH2U_d,thS);
    wz_rows_k<<<grid,blk>>>(r2S);
    solve5_k<<<1,1>>>(cn1S,LUCH_d,r2S);
    cudaDeviceSynchronize();
    double2 NCh[NY],RCh[NY],R1h[NY],THh[NY],R2h[NY],CN1h[NY];
    get_col(NCh,ncS); get_col(RCh,rcS); get_col(R1h,r1S);
    get_col(THh,thS); get_col(R2h,r2S); get_col(CN1h,cn1S);
    gate(UNAMES[u],"G-C7d NC bits",cmp2col(NCh,NCg));
    gate(UNAMES[u],"G-C7e RC bits",cmp2col(RCh,RCg));
    gate(UNAMES[u],"G-C7f R1 bits",cmp2col(R1h,R1g));
    gate(UNAMES[u],"G-C7g TH bits",cmp2col(THh,THg));
    gate(UNAMES[u],"G-C7h R2 bits",cmp2col(R2h,R2g));
    gate(UNAMES[u],"G-C7i CN1 bits",cmp2col(CN1h,CN1g));

    // ---- NS substep: C5-certified consumers fed NON-ZERO F ----
    // d2khy: rhmv5(RH2)*hy -> solve5(LU2) -> -K2*hy
    rhmv5_k<<<grid,blk>>>(tmp1,RH2U_d,hyS);
    solve5_k<<<1,1>>>(d2pre,LU2f_d,tmp1);
    ksub_k<<<grid,blk>>>(d2k,d2pre,hyS,K2g);
    // dhy: rhmv5(RH1)*hy -> solve3(LU1)
    rhmv5_k<<<grid,blk>>>(tmp1,RH1U_d,hyS);
    solve3_k<<<1,1>>>(dhyS,LU1f_d,tmp1);
    // b = ((1j*K)*ht + dhy)/DT + commc*d2k
    bsrc_k<<<grid,blk>>>(bS,htS,dhyS,d2k,commc_d,Kg,DT);
    // fqx/fqy = F*rhoinv (QUOTIENT-FIRST; REAL F this stage)
    fqscale_k<<<grid,blk>>>(fqxS,FxS,rhoinv_d);
    fqscale_k<<<grid,blk>>>(fqyS,FyS,rhoinv_d);
    // dfqy = d1_apply(fqy)
    rhmv5_k<<<grid,blk>>>(tmp1,RH1U_d,fqyS);
    solve3_k<<<1,1>>>(dfqyS,LU1f_d,tmp1);
    // b = b + ((1j*K)*fqx + dfqy)
    divfr_k<<<grid,blk>>>(bS,fqxS,dfqyS,Kg);
    // wall rows d0/d1 + FD (htw gathered host-side from HT; COMPLEX
    // fy0/fyn = the DEVICE Fy ends read back above; upz=0: arms ACTIVE)
    double2 htw[6];
    for(int q=0;q<3;q++){ htw[q]=HTh[q]; htw[3+q]=HTh[NY-3+q]; }
    cudaMemcpy(htw_d,htw,(size_t)6*16,cudaMemcpyHostToDevice);
    wall_rows_k<<<1,1>>>(y_d,htw_d,muw0,muw1,FYh_d[0],FYh_d[NY-1],Kg,0,
                         FD_d,dout_d,tdbg_d);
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
    lhmv3_k<<<grid,blk>>>(lfxS,LH2U_d,FxS);
    badd_wz_k<<<grid,blk>>>(buS,lfxS);
    // wv = rho*hy/DT; bv = lh2_mv(wv) - ldp + lh2_mv(Fy); walls 0
    scale_dt_k<<<grid,blk>>>(wvS,rho_d,hyS,DT);
    lhmv3_k<<<grid,blk>>>(bvS,LH2U_d,wvS);
    lhmv3_k<<<grid,blk>>>(ldpS,LH2U_d,dpS);
    bsub_k<<<grid,blk>>>(bvS,ldpS);
    lhmv3_k<<<grid,blk>>>(lfyS,LH2U_d,FyS);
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
    gate(UNAMES[u],"G-C7j RHS2 bits",cmp2vec(RHS2h,RHS2g,2*NY));
    gate(UNAMES[u],"G-C7k PQY2 bits",cmp2vec(PQY2h,PQY2g,2*NY));
    gate(UNAMES[u],"G-C7l UN bits",cmp2col(UNh,UNg));
    gate(UNAMES[u],"G-C7m VN bits",cmp2col(VNh,VNg));
    if(K2g==0.0){
      // G-C7n STRUCT k0: FX VALUE exactly zero at every row (the 1j*0
      // coefficient kills the value; -0.0==0.0 is true) AND FX BITS bit-equal
      // to the golden (the measured +/-0 pattern pinned bitwise).
      int vall=1;
      for(int q=0;q<NY;q++){
        if(FXh_d[q].x!=0.0||FXh_d[q].y!=0.0){vall=0;break;}
      }
      gate(UNAMES[u],"G-C7n STRUCT k0",vall&&cmp2col(FXh_d,FXh));
    }
  }
  printf("SUMMARY pass=%d fail=%d\n",cnt_pass,cnt_fail);
  return cnt_fail;
}
