/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- C6 GATE TEST: CH two-stage device chain vs the frozen
//                     replica (c6_golden_dump.txt, run_golden_c6.py
//                     9aa28911; pin_c6.md; canvas sec 19). Compares, bit-exact:
//        per unit (12): G-C6a MTH bits (assemth_k vs golden); G-C6b LUTH
//        bits (lu_factor5_k in place on the copy); G-C6c MCH bits;
//        G-C6d LUCH bits; G-C6e KAPTHMIN bits (host recompute from the
//        device factors, C1 G-C1b pattern); G-C6f KAPCHMIN bits; G-C6g NC
//        bits; G-C6h RC bits; G-C6i R1 bits (post-wall-zero); G-C6j TH
//        bits; G-C6k R2 bits (post-wall-zero); G-C6l CN1 bits.
//        G-C6m STRUCT k0 (k=0 units): roundtripped VT all +0.0 bits (input
//        slaving verified device-side) AND NC bit-equal to the golden (the
//        measured +/-0 pattern pinned bitwise). 50 gates total.
// BUILD: ----------- nvcc -fmad=false -O2 -DNY=257 -DNX=256 -DNZ=129
//          test_c6_ch.cu mod_ch.cu mod_deriv3.cu mod_wall.cu mod_pq.cu
//          -o test_c6_ch -I. -arch=<sm of the card>
//         (five TUs; module TUs deliberately include nothing - NY/NX/NZ via
//          -D. SECTION PARSER: two token pairs per boundary. COMPARISON
//          LOOPS: distinct variables, no shadowing. COLUMN COPIES: per-row
//          16-byte transfers, put_col/get_col - the C3 v4 lesson.)
// RUN:   ----------- ./test_c6_ch < /path/to/c6_golden_dump.txt
// VERDICT:--------- one line per gate per unit + SUMMARY; exit = #fails.
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
#include"head.h"
#include<string.h>
#include<stdlib.h>
#include<math.h>

extern "C" __global__ void lu_factor5_k(double *LU);
extern "C" __global__ void lhmv3_k(double2*,const double*,const double2*);
extern "C" __global__ void solve5_k(double2*,const double*,const double2*);
extern "C" __global__ void wall_rows_k(const double*,const double2*,
    double,double,double2,double2,double,int,double*,double2*,double2*);
extern "C" __global__ void assemth_k(double*,const double*,const double*,
    const double*,double,double,double);
extern "C" __global__ void assemch_k(double*,const double*,const double*,
    const double*,double,double);
extern "C" __global__ void nc_k(double2*,const double*,const double*,
    const double2*,const double2*,double);
extern "C" __global__ void rc_k(double2*,const double2*,const double2*,
    const double2*,const double2*,const double*,double);
extern "C" __global__ void wz_rows_k(double2*);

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
  scanf("%63s",w); double fac_th0=bits2d();             // FAC_TH0
  scanf("%63s",w); double f1_th=bits2d();               // F1_TH
  scanf("%63s",w); double fac_ch0=bits2d();             // FAC_CH0
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN Y
  double *Yh=(double*)malloc((size_t)NY*8);
  read_band(Yh,NY);
  scanf("%63s",w); scanf("%63s",w);                     // END Y
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN LH2U
  double *LH2Uh=(double*)malloc((size_t)3*NY*8);
  read_band(LH2Uh,3*NY);
  scanf("%63s",w); scanf("%63s",w);                     // END LH2U
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN RH2U
  double *RH2Uh=(double*)malloc((size_t)5*NY*8);
  read_band(RH2Uh,5*NY);
  scanf("%63s",w); scanf("%63s",w);                     // END RH2U
  scanf("%63s",w); scanf("%63s",w);                     // END GLOBAL

  double *y_d,*LH2U_d,*RH2U_d;
  cudaMalloc(&y_d,(size_t)NY*8);
  cudaMalloc(&LH2U_d,(size_t)3*NY*8); cudaMalloc(&RH2U_d,(size_t)5*NY*8);
  cudaMemcpy(y_d,Yh,(size_t)NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(LH2U_d,LH2Uh,(size_t)3*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(RH2U_d,RH2Uh,(size_t)5*NY*8,cudaMemcpyHostToDevice);

  // FD ONCE, globally (sim mirror: fd_wall_rows(Y) is y-geometry only;
  // FDout in wall_rows_k depends only on y - htw/muw feed dout, unused here)
  cudaMemset(htw_d,0,(size_t)6*16);
  wall_rows_k<<<1,1>>>(y_d,htw_d,0.0,0.0,make_double2(0.0,0.0),
                       make_double2(0.0,0.0),0.0,0,FD_d,dout_d,tdbg_d);
  cudaDeviceSynchronize();

  // work arrays (columns) + band/factor + FD buffers
  double2 *ctS,*utS,*vtS,*cS,*cmS,*htS,*ncS,*rcS,*r1S,*thS,*r2S,*cn1S,*tmp1;
  cudaMalloc(&ctS,(size_t)NY*S*16); cudaMalloc(&utS,(size_t)NY*S*16);
  cudaMalloc(&vtS,(size_t)NY*S*16); cudaMalloc(&cS,(size_t)NY*S*16);
  cudaMalloc(&cmS,(size_t)NY*S*16); cudaMalloc(&htS,(size_t)NY*S*16);
  cudaMalloc(&ncS,(size_t)NY*S*16); cudaMalloc(&rcS,(size_t)NY*S*16);
  cudaMalloc(&r1S,(size_t)NY*S*16); cudaMalloc(&thS,(size_t)NY*S*16);
  cudaMalloc(&r2S,(size_t)NY*S*16); cudaMalloc(&cn1S,(size_t)NY*S*16);
  cudaMalloc(&tmp1,(size_t)NY*S*16);
  double *c0_d,*dc0_d,*chc_d,*MTH_d,*MCH_d,*LUTH_d,*LUCH_d,*FD_d;
  cudaMalloc(&c0_d,(size_t)NY*8); cudaMalloc(&dc0_d,(size_t)NY*8);
  cudaMalloc(&chc_d,(size_t)NY*8);
  cudaMalloc(&MTH_d,(size_t)5*NY*8); cudaMalloc(&MCH_d,(size_t)5*NY*8);
  cudaMalloc(&LUTH_d,(size_t)5*NY*8); cudaMalloc(&LUCH_d,(size_t)5*NY*8);
  cudaMalloc(&FD_d,(size_t)10*8);
  double2 *dout_d,*htw_d,*tdbg_d;
  cudaMalloc(&dout_d,(size_t)2*16); cudaMalloc(&htw_d,(size_t)6*16);
  cudaMalloc(&tdbg_d,(size_t)16);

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
    (void)muw0; (void)muw1;               // parsed for alignment; FD is y-only
    scanf("%63s",w); double kapth=bits2d();            // KAPTH
    scanf("%63s",w); double minth=bits2d();            // MINTH
    scanf("%63s",w); double kapch=bits2d();            // KAPCH
    scanf("%63s",w); double minch=bits2d();            // MINCH
    double C0h[NY],DC0h[NY],CHCh[NY];
    double MTHg[5*NY],MCHg[5*NY],LUTHg[5*NY],LUCHg[5*NY];
    double2 CTh[NY],UTh[NY],VTh[NY],Ch[NY],CMh[NY],HTh[NY];
    double2 NCg[NY],RCg[NY],R1g[NY],THg[NY],R2g[NY],CN1g[NY];
    scanf("%63s",w); scanf("%63s",w); read_band(C0h,NY); scanf("%63s",w); scanf("%63s",w);    // C0
    scanf("%63s",w); scanf("%63s",w); read_band(DC0h,NY); scanf("%63s",w); scanf("%63s",w);   // DC0
    scanf("%63s",w); scanf("%63s",w); read_band(CHCh,NY); scanf("%63s",w); scanf("%63s",w);   // CH_C
    scanf("%63s",w); scanf("%63s",w); read_band(MTHg,5*NY); scanf("%63s",w); scanf("%63s",w); // MTH
    scanf("%63s",w); scanf("%63s",w); read_band(MCHg,5*NY); scanf("%63s",w); scanf("%63s",w); // MCH
    scanf("%63s",w); scanf("%63s",w); read_band(LUTHg,5*NY); scanf("%63s",w); scanf("%63s",w);// LUTH
    scanf("%63s",w); scanf("%63s",w); read_band(LUCHg,5*NY); scanf("%63s",w); scanf("%63s",w);// LUCH
    scanf("%63s",w); scanf("%63s",w); read_cplx(CTh,NY); scanf("%63s",w); scanf("%63s",w);    // CT
    scanf("%63s",w); scanf("%63s",w); read_cplx(UTh,NY); scanf("%63s",w); scanf("%63s",w);    // UT
    scanf("%63s",w); scanf("%63s",w); read_cplx(VTh,NY); scanf("%63s",w); scanf("%63s",w);    // VT
    scanf("%63s",w); scanf("%63s",w); read_cplx(Ch,NY); scanf("%63s",w); scanf("%63s",w);     // C
    scanf("%63s",w); scanf("%63s",w); read_cplx(CMh,NY); scanf("%63s",w); scanf("%63s",w);    // CM
    scanf("%63s",w); scanf("%63s",w); read_cplx(HTh,NY); scanf("%63s",w); scanf("%63s",w);    // HT
    scanf("%63s",w); scanf("%63s",w); read_cplx(NCg,NY); scanf("%63s",w); scanf("%63s",w);    // NC
    scanf("%63s",w); scanf("%63s",w); read_cplx(RCg,NY); scanf("%63s",w); scanf("%63s",w);    // RC
    scanf("%63s",w); scanf("%63s",w); read_cplx(R1g,NY); scanf("%63s",w); scanf("%63s",w);    // R1
    scanf("%63s",w); scanf("%63s",w); read_cplx(THg,NY); scanf("%63s",w); scanf("%63s",w);    // TH
    scanf("%63s",w); scanf("%63s",w); read_cplx(R2g,NY); scanf("%63s",w); scanf("%63s",w);    // R2
    scanf("%63s",w); scanf("%63s",w); read_cplx(CN1g,NY); scanf("%63s",w); scanf("%63s",w);   // CN1
    printf("UNIT %s\n",UNAMES[u]);

    put_col(ctS,CTh); put_col(utS,UTh); put_col(vtS,VTh);
    put_col(cS,Ch); put_col(cmS,CMh); put_col(htS,HTh);
    cudaMemcpy(c0_d,C0h,(size_t)NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(dc0_d,DC0h,(size_t)NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(chc_d,CHCh,(size_t)NY*8,cudaMemcpyHostToDevice);

    // FD already computed globally (y-only); straight to the assemblies
    // M_th assembly + factor on a copy (in place)
    assemth_k<<<1,1>>>(MTH_d,LH2U_d,RH2U_d,FD_d,K2g,fac_th0,f1_th);
    cudaMemcpy(LUTH_d,MTH_d,(size_t)5*NY*8,cudaMemcpyDeviceToDevice);
    lu_factor5_k<<<1,1>>>(LUTH_d);
    // M_ch assembly + factor on a copy (in place)
    assemch_k<<<1,1>>>(MCH_d,LH2U_d,RH2U_d,FD_d,K2g,fac_ch0);
    cudaMemcpy(LUCH_d,MCH_d,(size_t)5*NY*8,cudaMemcpyDeviceToDevice);
    lu_factor5_k<<<1,1>>>(LUCH_d);
    cudaDeviceSynchronize();
    double MTHh[5*NY],MCHh[5*NY],LUTHh[5*NY],LUCHh[5*NY];
    cudaMemcpy(MTHh,MTH_d,(size_t)5*NY*8,cudaMemcpyDeviceToHost);
    cudaMemcpy(MCHh,MCH_d,(size_t)5*NY*8,cudaMemcpyDeviceToHost);
    cudaMemcpy(LUTHh,LUTH_d,(size_t)5*NY*8,cudaMemcpyDeviceToHost);
    cudaMemcpy(LUCHh,LUCH_d,(size_t)5*NY*8,cudaMemcpyDeviceToHost);
    gate(UNAMES[u],"G-C6a MTH bits",cmpdvec(MTHh,MTHg,5*NY));
    gate(UNAMES[u],"G-C6b LUTH bits",cmpdvec(LUTHh,LUTHg,5*NY));
    gate(UNAMES[u],"G-C6c MCH bits",cmpdvec(MCHh,MCHg,5*NY));
    gate(UNAMES[u],"G-C6d LUCH bits",cmpdvec(LUCHh,LUCHg,5*NY));
    double dmt=0.0,dmnt=1e300,dmc=0.0,dmnc=1e300;
    for(int r=0;r<NY;r++){
      double at=fabs(LUTHh[r*5+2]); if(at>dmt)dmt=at; if(at<dmnt)dmnt=at;
      double ac=fabs(LUCHh[r*5+2]); if(ac>dmc)dmc=ac; if(ac<dmnc)dmnc=ac;
    }
    double kapt=dmt/dmnt, mpt=dmnt, kapc=dmc/dmnc, mpc=dmnc;
    unsigned long long a1,a2,a3,a4,b1,b2,b3,b4;
    memcpy(&a1,&kapt,8); memcpy(&b1,&kapth,8);
    memcpy(&a2,&mpt,8);  memcpy(&b2,&minth,8);
    memcpy(&a3,&kapc,8); memcpy(&b3,&kapch,8);
    memcpy(&a4,&mpc,8);  memcpy(&b4,&minch,8);
    gate(UNAMES[u],"G-C6e KAPTHMIN bits",(a1==b1)&&(a2==b2));
    gate(UNAMES[u],"G-C6f KAPCHMIN bits",(a3==b3)&&(a4==b4));

    // CH chain (run_cd make_step CH substep, verbatim order)
    nc_k<<<grid,blk>>>(ncS,c0_d,dc0_d,utS,vtS,Kg);
    rc_k<<<grid,blk>>>(rcS,cS,cmS,ctS,ncS,chc_d,DT3);
    lhmv3_k<<<grid,blk>>>(r1S,LH2U_d,rcS);
    wz_rows_k<<<grid,blk>>>(r1S);
    solve5_k<<<1,1>>>(thS,LUTH_d,r1S);
    lhmv3_k<<<grid,blk>>>(r2S,LH2U_d,thS);
    wz_rows_k<<<grid,blk>>>(r2S);
    solve5_k<<<1,1>>>(cn1S,LUCH_d,r2S);
    cudaDeviceSynchronize();

    double2 NCh[NY],RCh[NY],R1h[NY],THh[NY],R2h[NY],CN1h[NY],VTrt[NY];
    get_col(NCh,ncS); get_col(RCh,rcS); get_col(R1h,r1S);
    get_col(THh,thS); get_col(R2h,r2S); get_col(CN1h,cn1S);
    gate(UNAMES[u],"G-C6g NC bits",cmp2col(NCh,NCg));
    gate(UNAMES[u],"G-C6h RC bits",cmp2col(RCh,RCg));
    gate(UNAMES[u],"G-C6i R1 bits",cmp2col(R1h,R1g));
    gate(UNAMES[u],"G-C6j TH bits",cmp2col(THh,THg));
    gate(UNAMES[u],"G-C6k R2 bits",cmp2col(R2h,R2g));
    gate(UNAMES[u],"G-C6l CN1 bits",cmp2col(CN1h,CN1g));
    if(K2g==0.0){
      get_col(VTrt,vtS);               // device-side roundtrip of the input
      int vtok=1;
      for(int q=0;q<NY;q++){
        unsigned long long ax,ay;
        memcpy(&ax,&VTrt[q].x,8); memcpy(&ay,&VTrt[q].y,8);
        if(ax!=0ull||ay!=0ull){vtok=0;break;}
      }
      gate(UNAMES[u],"G-C6m STRUCT k0",vtok&&cmp2col(NCh,NCg));
    }
  }
  printf("SUMMARY pass=%d fail=%d\n",cnt_pass,cnt_fail);
  return cnt_fail;
}
