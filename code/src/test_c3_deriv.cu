/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- C3 GATE TEST: deriv/Helmholtz apply kernels vs the
//                     frozen replica (c3_golden_dump.txt, run_golden_c3.py
//                     c1f2d551; pin_c3.md d38b8060 amended 8c1cc9bc v2 (serve-name rule), canvas
//                     section 17). Compares, bit-exact:
//        G-C3a  LU1 = band_factor(LH1,1,1) device factors vs golden
//        G-C3b  LU2 = band_factor(LH2,2,2) device factors vs golden
//        per unit (3): D2K bits (RH2*f -> solve5 -> -K2*f vs D2G);
//        D2PURE bits (pre-subtraction solve output vs D2PURE);
//        D1 bits (RH1*Phi -> solve3 vs D1G); LH1 bits (lhmv3 vs golden);
//        LH2 bits (lhmv3 on the 3-slot LH2 vs golden)
//        structural (U3, K2==0): post-K2 output bit-equal to the
//        pre-subtraction output (the -K2*f term exactly annihilated)
// BUILD: ----------- nvcc -fmad=false -O2 -DNY=257 -DNX=256 -DNZ=129 test_c3_deriv.cu mod_deriv3.cu -o test_c3_deriv -I. -arch=<sm of the card>
//         (two TUs; mod_deriv3.cu deliberately includes nothing - NY/NX/NZ
//          via -D. SECTION PARSER: every dump boundary consumes TWO token
//          pairs (END + BEGIN) - the C1 v3 lesson, canvas sec 15 amend 3.
//          COMPARISON LOOPS: distinct loop variables, no shadowing - the
//          C2 lesson, dry-audit (d).)
// RUN:   ----------- ./test_c3_deriv < /path/to/c3_golden_dump.txt
// VERDICT:--------- one line per gate per unit + SUMMARY; exit = #fails.
// v3:--------------- tok_int() definition added (line-61 call had none;
//          caught at VER C3 v4 STEP 0 adjudication, pre-build). Semantics untouched.
// v4:--------------- COLUMN-STRIDED host-device copies. Device arrays are
//          NY*S row-major (i*S+k); v3 moved the per-unit column with ONE
//          contiguous NY*16 copy, which lands the input at row 0 cols 0..256
//          and reads back the same wrong bytes (only element [0] live) -
//          the v6 STEP 9 15/15 FAIL root cause, reproduced bit-level by the
//          server-side sim (exact PASS identity incl. vacuous STRUCT).
//          Column copies are now per-row 16-byte transfers. A first-mismatch
//          diagnostic (row + got/ref bits) prints on FAIL only. Everything
//          else byte-identical to v3.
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
// device arrays are NY*S row-major (i*S+k); column k=0 is strided. Per-row
// 16-byte copies use only the cudaMemcpy path already proven in this binary.
static void put_col(double2 *dev,const double2 *h){
  for(int i=0;i<NY;i++){ cudaMemcpy(dev+(size_t)i*NX*NZ,h+i,16,cudaMemcpyHostToDevice); } }
static void get_col(double2 *h,const double2 *dev){
  for(int i=0;i<NY;i++){ cudaMemcpy(h+i,dev+(size_t)i*NX*NZ,16,cudaMemcpyDeviceToHost); } }

int main(){
  char tag[64], w[64];
  int S=NX*NZ;
  // ---- GLOBAL section ----
  scanf("%63s",tag); scanf("%63s",tag);                 // BEGIN GLOBAL
  scanf("%63s",w); long long ny=tok_int();              // NY
  if(ny!=NY){printf("  FATAL: dump NY=%lld != NY=%d\n",ny,NY);return 2;}
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN LH1
  double *LH1h=(double*)malloc(3*NY*8);
  for(int q=0;q<3*NY;q++){LH1h[q]=bits2d();}
  scanf("%63s",w); scanf("%63s",w);                     // END LH1
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN RH1
  double *RH1h=(double*)malloc(5*NY*8);
  for(int q=0;q<5*NY;q++){RH1h[q]=bits2d();}
  scanf("%63s",w); scanf("%63s",w);                     // END RH1
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN LH2
  double *LH2h=(double*)malloc(3*NY*8);
  for(int q=0;q<3*NY;q++){LH2h[q]=bits2d();}
  scanf("%63s",w); scanf("%63s",w);                     // END LH2
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN RH2
  double *RH2h=(double*)malloc(5*NY*8);
  for(int q=0;q<5*NY;q++){RH2h[q]=bits2d();}
  scanf("%63s",w); scanf("%63s",w);                     // END RH2
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN LU1G
  double *LU1g=(double*)malloc(3*NY*8);
  for(int q=0;q<3*NY;q++){LU1g[q]=bits2d();}
  scanf("%63s",w); scanf("%63s",w);                     // END LU1G
  scanf("%63s",w); scanf("%63s",w);                     // BEGIN LU2G
  double *LU2g=(double*)malloc(5*NY*8);
  for(int q=0;q<5*NY;q++){LU2g[q]=bits2d();}
  scanf("%63s",w); scanf("%63s",w);                     // END LU2G
  scanf("%63s",w); scanf("%63s",w);                     // END GLOBAL
  // ---- device setup ----
  double *LH1d,*RH1d,*LH2d3,*RH2d,*LU1d,*LU2d;
  cudaMalloc((void**)&LH1d,3*NY*8); cudaMalloc((void**)&RH1d,5*NY*8);
  cudaMalloc((void**)&LH2d3,3*NY*8); cudaMalloc((void**)&RH2d,5*NY*8);
  cudaMalloc((void**)&LU1d,3*NY*8); cudaMalloc((void**)&LU2d,5*NY*8);
  cudaMemcpy(LH1d,LH1h,3*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(RH1d,RH1h,5*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(LH2d3,LH2h,3*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(RH2d,RH2h,5*NY*8,cudaMemcpyHostToDevice);
  // 5-slot factor input = pure index shift of the 3-slot LH2 (pin_c3 amend 3):
  // slot s = 3-slot slot s-1 for s=1..3, exact 0.0 fill at s=0,4
  double *LH2h5=(double*)calloc(5*NY,8);
  for(int i=0;i<NY;i++){
    LH2h5[i*5+0]=0.0;
    for(int s=1;s<4;s++){LH2h5[i*5+s]=LH2h[i*3+(s-1)];}
    LH2h5[i*5+4]=0.0;
  }
  cudaMemcpy(LU2d,LH2h5,5*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(LU1d,LH1h,3*NY*8,cudaMemcpyHostToDevice);  // factor in place
  // ---- factor gates (new C3 device content) ----
  lu_factor3_k<<<1,1>>>(LU1d);
  lu_factor5_k<<<1,1>>>(LU2d);
  double *LU1o=(double*)malloc(3*NY*8), *LU2o=(double*)malloc(5*NY*8);
  cudaMemcpy(LU1o,LU1d,3*NY*8,cudaMemcpyDeviceToHost);
  cudaMemcpy(LU2o,LU2d,5*NY*8,cudaMemcpyDeviceToHost);
  { int ok=1; for(int q=0;q<3*NY;q++){ if(!cmpd(LU1o[q],LU1g[q])){ok=0;break;} }
    gate("GLOBAL","G-C3a LU1 bits",ok); }
  { int ok=1; for(int q=0;q<5*NY;q++){ if(!cmpd(LU2o[q],LU2g[q])){ok=0;break;} }
    gate("GLOBAL","G-C3b LU2 bits",ok); }
  // ---- per-unit working arrays (column k=0 only; kernels index i*S+0) ----
  double2 *ctd,*phid,*rhs1d,*rhs2d,*d2pred,*d2kd,*d1d,*lh1d,*lh2d;
  cudaMalloc((void**)&ctd,NY*S*16);   cudaMalloc((void**)&phid,NY*S*16);
  cudaMalloc((void**)&rhs1d,NY*S*16); cudaMalloc((void**)&rhs2d,NY*S*16);
  cudaMalloc((void**)&d2pred,NY*S*16);cudaMalloc((void**)&d2kd,NY*S*16);
  cudaMalloc((void**)&d1d,NY*S*16);   cudaMalloc((void**)&lh1d,NY*S*16);
  cudaMalloc((void**)&lh2d,NY*S*16);
  double2 *hin=(double2*)malloc(NY*16);
  double2 *out=(double2*)malloc(NY*16);
  dim3 grid(1,1), blk(1,NY);
  while(scanf("%63s",tag)==1){
    if(strcmp(tag,"UNIT")!=0){continue;}
    scanf("%63s",tag);
    printf("UNIT %s\n",tag);
    scanf("%63s",w); double K=bits2d();                 // "K"
    scanf("%63s",w); double K2=bits2d();                // "K2"
    (void)K;
    scanf("%63s",w); scanf("%63s",w);                   // BEGIN CT
    for(int i=0;i<NY;i++){hin[i].x=bits2d();hin[i].y=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                   // END CT
    put_col(ctd,hin);
    scanf("%63s",w); scanf("%63s",w);                   // BEGIN PHI
    for(int i=0;i<NY;i++){hin[i].x=bits2d();hin[i].y=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                   // END PHI
    put_col(phid,hin);
    scanf("%63s",w); scanf("%63s",w);                   // BEGIN D2G
    double2 *d2g=(double2*)malloc(NY*16);
    for(int i=0;i<NY;i++){d2g[i].x=bits2d();d2g[i].y=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                   // END D2G
    scanf("%63s",w); scanf("%63s",w);                   // BEGIN D2PURE
    double2 *d2p=(double2*)malloc(NY*16);
    for(int i=0;i<NY;i++){d2p[i].x=bits2d();d2p[i].y=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                   // END D2PURE
    scanf("%63s",w); scanf("%63s",w);                   // BEGIN D1G
    double2 *d1g=(double2*)malloc(NY*16);
    for(int i=0;i<NY;i++){d1g[i].x=bits2d();d1g[i].y=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                   // END D1G
    scanf("%63s",w); scanf("%63s",w);                   // BEGIN LH1G
    double2 *lh1g=(double2*)malloc(NY*16);
    for(int i=0;i<NY;i++){lh1g[i].x=bits2d();lh1g[i].y=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                   // END LH1G
    scanf("%63s",w); scanf("%63s",w);                   // BEGIN LH2G
    double2 *lh2g=(double2*)malloc(NY*16);
    for(int i=0;i<NY;i++){lh2g[i].x=bits2d();lh2g[i].y=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                   // END LH2G
    // ---- apply chain (column k=0) ----
    rhmv5_k<<<grid,blk>>>(rhs2d,RH2d,ctd);              // rhs2 = RH2*ct
    solve5_k<<<1,1>>>(d2pred,LU2d,rhs2d);               // d2pre = LU2^-1 rhs2
    ksub_k<<<grid,blk>>>(d2kd,d2pred,ctd,K2);           // d2k = d2pre - K2*ct
    rhmv5_k<<<grid,blk>>>(rhs1d,RH1d,phid);             // rhs1 = RH1*Phi
    solve3_k<<<1,1>>>(d1d,LU1d,rhs1d);                  // d1 = LU1^-1 rhs1
    lhmv3_k<<<grid,blk>>>(lh1d,LH1d,phid);              // lh1 = LH1*Phi
    lhmv3_k<<<grid,blk>>>(lh2d,LH2d3,phid);             // lh2 = LH2*Phi (3-slot)
    cudaDeviceSynchronize();
    // ---- gates ----
    get_col(out,d2kd);
    gate(tag,"G-C3c D2K bits",cmp2col(out,d2g));
    get_col(out,d2pred);
    gate(tag,"G-C3d D2PURE bits",cmp2col(out,d2p));
    get_col(out,d1d);
    gate(tag,"G-C3e D1 bits",cmp2col(out,d1g));
    get_col(out,lh1d);
    gate(tag,"G-C3f LH1 bits",cmp2col(out,lh1g));
    get_col(out,lh2d);
    gate(tag,"G-C3g LH2 bits",cmp2col(out,lh2g));
    if(K2==0.0){ // structural: -K2*f annihilates exactly
      get_col(out,d2kd);
      double2 *pre=(double2*)malloc(NY*16);
      get_col(pre,d2pred);
      gate(tag,"G-C3h STRUCT k0",cmp2col(out,pre));
      free(pre);
    }
    free(d2g); free(d2p); free(d1g); free(lh1g); free(lh2g);
  }
  printf("SUMMARY pass=%d fail=%d\n",cnt_pass,cnt_fail);
  return cnt_fail;
}
