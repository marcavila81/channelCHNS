/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- C1 GATE TEST: PQ_solve_k vs the frozen Python replica.
//                     Reads c1_golden_dump.txt (bit-pattern hex from
//                     run_golden_c1.py, the certified replica side; pin
//                     pin_c1.md, canvas section 15) and compares:
//        G-C1a  assembled bands (kernel AB_dbg)  bit-exact vs golden M
//        G-C1b  LU bands (kernel LU_dbg)         bit-exact vs golden LU;
//               kappa/minpiv recomputed host-side, bit-exact vs golden
//        G-C1c  solution x                        bit-exact vs golden SOL;
//               host residual <= max(1e-10, 100*eps*kappa)
//        G-C1d  k=0 pin structural (row 3 = P_1: 1 at col 3, rhs[3] = 0)
//        G-C1e  min pivot >= 1e-8 (dense contingency never fires)
// BUILD:  ----------- nvcc -fmad=false -O2 -DNY=257 -DNX=256 -DNZ=129 test_c1_pq.cu mod_pq.cu -o test_c1_pq -I. -arch=<sm of the card>
//         (two TUs: PQ_solve_k is defined in mod_pq.cu; NY/NX/NZ reach the
//          kernel TU only via -D — it deliberately includes nothing. AMEND 2
//          of record: the section parser originally consumed the BEGIN tokens
//          of the LU/RHS/SOL sections as data (VER C1 CLUSTER GATE v3
//          finding); fixed by consuming END + BEGIN as two token pairs.)
// RUN:    ----------- ./test_c1_pq < /path/to/c1_golden_dump.txt
// VERDICT:----------- one line per gate per unit + SUMMARY; exit = #fails.
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
#include"head.h"
#include<string.h>
#include<stdlib.h>

extern "C" __global__ void PQ_solve_k(const double*,const double*,const double*,
    const double*,double,const double2*,double2*,double*,double*);

#define NB 13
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
static void tok_str(char *s,int cap){ int c; while((c=getchar())!=EOF){ if(!(c==' '||c=='\n'||c=='\r'||c=='\t')) break; }
  int n=0; while(c!=EOF&&c!=' '&&c!='\n'&&c!='\r'&&c!='\t'){ if(n<cap-1) s[n++]=(char)c; c=getchar(); } s[n]=0;
  if(c!=EOF) ungetc(c,stdin); }
// input redirects the dump into stdin: ./test_c1_pq < c1_golden_dump.txt

static int cnt_fail=0, cnt_pass=0;
static void gate(const char *unit,const char *name,int ok){
  printf("  %-9s %-28s %s\n",unit,name,ok?"PASS":"FAIL");
  if(ok){cnt_pass++;}else{cnt_fail++;}
}

int main(){
  // NY from head.h must match the dump
  char tag[64];
  while(scanf("%63s",tag)==1){
    if(strcmp(tag,"UNIT")!=0){continue;}
    scanf("%63s",tag);
    printf("UNIT %s\n",tag);
    char w[64];
    scanf("%63s",w); long long n2=tok_int();           // "N2"
    scanf("%63s",w); long long ml=tok_int();           // "ML"
    scanf("%63s",w); long long mu=tok_int();           // "MU"
    scanf("%63s",w); double kapg=bits2d();             // "KAPPA"
    scanf("%63s",w); double mpvg=bits2d();             // "MINPIV"
    scanf("%63s",w); double resg=bits2d();             // "RES"
    (void)ml;(void)mu;
    if(n2!=2*NY){printf("  FATAL: dump n2=%lld != 2*NY=%d\n",n2,2*NY);return 2;}

    // inputs (token stream: "BEGIN <name>" ... rows ... "END <name>")
    scanf("%63s",w); scanf("%63s",w);                  // BEGIN IN_LH1
    double *LH_1=(double*)malloc(3*NY*8);
    for(int i=0;i<NY;i++){for(int a=0;a<3;a++){LH_1[i*3+a]=bits2d();}}
    scanf("%63s",w); scanf("%63s",w);                  // END IN_LH1
    scanf("%63s",w); scanf("%63s",w);                  // BEGIN IN_RH1
    double *RH_1=(double*)malloc(5*NY*8);
    for(int i=0;i<NY;i++){for(int a=0;a<5;a++){RH_1[i*5+a]=bits2d();}}
    scanf("%63s",w); scanf("%63s",w);                  // END IN_RH1
    scanf("%63s",w); scanf("%63s",w);                  // BEGIN IN_RHOINV
    double *rhoinv=(double*)malloc(NY*8);
    for(int i=0;i<NY;i++){rhoinv[i]=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                  // END IN_RHOINV
    scanf("%63s",w); scanf("%63s",w);                  // BEGIN IN_FD
    double *FDh=(double*)malloc(10*8);
    for(int a=0;a<10;a++){FDh[a]=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                  // END IN_FD
    scanf("%63s",w); double k2=bits2d();               // "K2" <hex>

    // golden M, LU
    scanf("%63s",w); scanf("%63s",w);                  // BEGIN M
    double *Mg=(double*)malloc((size_t)n2*13*8);
    for(long long r=0;r<n2;r++){for(int d=0;d<13;d++){Mg[r*13+d]=bits2d();}}
    scanf("%63s",w); scanf("%63s",w);                  // END M
    scanf("%63s",w); scanf("%63s",w);                  // BEGIN LU
    double *LUg=(double*)malloc((size_t)n2*13*8);
    for(long long r=0;r<n2;r++){for(int d=0;d<13;d++){LUg[r*13+d]=bits2d();}}
    scanf("%63s",w); scanf("%63s",w);                  // END LU
    scanf("%63s",w); scanf("%63s",w);                  // BEGIN RHS
    double2 *rhsh=(double2*)malloc((size_t)n2*16);
    for(long long i=0;i<n2;i++){rhsh[i].x=bits2d();rhsh[i].y=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                  // END RHS
    scanf("%63s",w); scanf("%63s",w);                  // BEGIN SOL
    double2 *solg=(double2*)malloc((size_t)n2*16);
    for(long long i=0;i<n2;i++){solg[i].x=bits2d();solg[i].y=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                  // END SOL

    // device buffers + kernel run (one thread: single-wavenumber semantics)
    double *dLH1,*dRH1,*drho,*dFD,*dABdbg,*dLUdbg; double2 *drhs,*dx;
    cudaMalloc(&dLH1,3*NY*8); cudaMalloc(&dRH1,5*NY*8); cudaMalloc(&drho,NY*8);
    cudaMalloc(&dFD,10*8); cudaMalloc(&dABdbg,(size_t)n2*13*8);
    cudaMalloc(&dLUdbg,(size_t)n2*13*8);
    cudaMalloc(&drhs,(size_t)n2*16); cudaMalloc(&dx,(size_t)n2*16);
    cudaMemcpy(dLH1,LH_1,3*NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(dRH1,RH_1,5*NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(drho,rhoinv,NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(dFD,FDh,10*8,cudaMemcpyHostToDevice);
    cudaMemcpy(drhs,rhsh,(size_t)n2*16,cudaMemcpyHostToDevice);
    PQ_solve_k<<<1,1>>>(dLH1,dRH1,drho,dFD,k2,drhs,dx,dABdbg,dLUdbg);
    cudaDeviceSynchronize();
    double *ABh=(double*)malloc((size_t)n2*13*8), *LUh=(double*)malloc((size_t)n2*13*8);
    double2 *xh=(double2*)malloc((size_t)n2*16);
    cudaMemcpy(ABh,dABdbg,(size_t)n2*13*8,cudaMemcpyDeviceToHost);
    cudaMemcpy(LUh,dLUdbg,(size_t)n2*13*8,cudaMemcpyDeviceToHost);
    cudaMemcpy(xh,dx,(size_t)n2*16,cudaMemcpyDeviceToHost);

    // G-C1a: assembled bands bit-exact
    int bad=0; for(long long r=0;r<n2;r++){for(int d=0;d<13;d++){
      unsigned long long a,b2; memcpy(&a,&ABh[r*13+d],8); memcpy(&b2,&Mg[r*13+d],8);
      if(a!=b2){bad++;} }}
    gate(tag,"G-C1a assembly bits",bad==0);

    // G-C1b: LU bands bit-exact + kappa/minpiv bits
    bad=0; for(long long r=0;r<n2;r++){for(int d=0;d<13;d++){
      unsigned long long a,b2; memcpy(&a,&LUh[r*13+d],8); memcpy(&b2,&LUg[r*13+d],8);
      if(a!=b2){bad++;} }}
    gate(tag,"G-C1b LU bits",bad==0);
    double dm=0.0,dmn=1e300;
    for(long long r=0;r<n2;r++){ double a=fabs(LUh[r*13+6]); if(a>dm)dm=a; if(a<dmn)dmn=a; }
    double kap=dm/dmn, mpv=dmn;
    unsigned long long a1,a2,b1,b2;
    memcpy(&a1,&kap,8); memcpy(&a2,&mpv,8); memcpy(&b1,&kapg,8); memcpy(&b2,&mpvg,8);
    gate(tag,"G-C1b kappa/minpiv bits",(a1==b1)&&(a2==b2));
    gate(tag,"G-C1e minpiv >= 1e-8",mpv>=1e-8);

    // G-C1c: solution bits + residual band
    bad=0; for(long long i=0;i<n2;i++){
      unsigned long long u1,u2,v1,v2;
      memcpy(&u1,&xh[i].x,8); memcpy(&v1,&solg[i].x,8);
      memcpy(&u2,&xh[i].y,8); memcpy(&v2,&solg[i].y,8);
      if(u1!=v1||u2!=v2){bad++;} }
    gate(tag,"G-C1c solution bits",bad==0);
    // host residual (banded rows; complex; M from the GOLDEN side, x device)
    double num=0.0,den=0.0;
    for(long long i=0;i<n2;i++){
      double sr=0.0,si=0.0;
      for(long long j=(i-6>0?i-6:0);j<(i+7<n2?i+7:n2);j++){
        double a=Mg[i*13+(int)(j-i)+6];
        sr+=a*xh[j].x; si+=a*xh[j].y;
      }
      double er=sr-rhsh[i].x, ei=si-rhsh[i].y;
      num+=er*er+ei*ei; den+=rhsh[i].x*rhsh[i].x+rhsh[i].y*rhsh[i].y;
    }
    double res=sqrt(num/den);
    double fl=(100.0*2.220446049250313e-16*kap>1e-10)?100.0*2.220446049250313e-16*kap:1e-10;
    gate(tag,"G-C1c residual <= floor",res<=fl);

    // G-C1d: k=0 pin structural (row 3 = P_1 = 0)
    if(k2==0.0){
      int ok=(rhsh[3].x==0.0&&rhsh[3].y==0.0);
      for(int d=0;d<13;d++){ double v=ABh[3*13+d];
        if(d==6){ ok=ok&&(v==1.0); } else { ok=ok&&(v==0.0); } }
      gate(tag,"G-C1d k=0 pin structural",ok);
    }
    // (resg informational)
    printf("  %-9s %-28s res=%.3e (golden %.3e, floor %.3e)\n",tag,"(info)",res,resg,fl);

    free(LH_1);free(RH_1);free(rhoinv);free(FDh);free(Mg);free(LUg);
    free(rhsh);free(solg);free(ABh);free(LUh);free(xh);
    cudaFree(dLH1);cudaFree(dRH1);cudaFree(drho);cudaFree(dFD);
    cudaFree(dABdbg);cudaFree(dLUdbg);cudaFree(drhs);cudaFree(dx);
  }
  printf("SUMMARY pass=%d fail=%d\n",cnt_pass,cnt_fail);
  return cnt_fail;
}
