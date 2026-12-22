/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- C2 GATE TEST: wall rows kernel vs the frozen replica
//                     (c2_golden_dump.txt, run_golden_c2.py 099b43c0; pin
//                     pin_c1 discipline, canvas section 16). Compares:
//        G-C2a  fd_wall_rows device coefficients  bit-exact vs golden FD
//        G-C2b  d0 (lower-wall Neumann data)      bit-exact vs golden
//        G-C2c  d1 (upper-wall Neumann data)      bit-exact vs golden
//        G-C2d  k=0 structural (units with K==0): the -ik*mu*sum term is
//               exactly annihilated (t == 0.0 both components)
// BUILD: ----------- nvcc -fmad=false -O2 -DNY=257 -DNX=256 -DNZ=129 test_c2_wall.cu mod_wall.cu -o test_c2_wall -I. -arch=<sm of the card>
//         (two TUs; mod_wall.cu deliberately includes nothing - NY via -D.
//          SECTION PARSER: every dump boundary consumes TWO token pairs
//          (END + BEGIN) - the C1 v3 lesson, canvas sec 15 amendment 3.)
// RUN:   ----------- ./test_c2_wall < /path/to/c2_golden_dump.txt
// VERDICT:--------- one line per gate per unit + SUMMARY; exit = #fails.
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
#include"head.h"
#include<string.h>
#include<stdlib.h>
#include<math.h>

extern "C" __global__ void wall_rows_k(const double*,const double2*,
    double,double,double2,double2,double,int,double*,double2*,double2*);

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
static void gate(const char *unit,const char *name,int ok){
  printf("  %-18s %-24s %s\n",unit,name,ok?"PASS":"FAIL");
  if(ok){cnt_pass++;}else{cnt_fail++;}
}

int main(){
  char tag[64];
  while(scanf("%63s",tag)==1){
    if(strcmp(tag,"UNIT")!=0){continue;}
    scanf("%63s",tag);
    printf("UNIT %s\n",tag);
    char w[64];
    scanf("%63s",w); long long ny=tok_int();           // "NY"
    scanf("%63s",w); double K=bits2d();                // "K"
    scanf("%63s",w); double K2=bits2d();               // "K2"
    scanf("%63s",w); long long upz=tok_int();          // "UPZ"
    (void)K2;
    if(ny!=NY){printf("  FATAL: dump NY=%lld != NY=%d\n",ny,NY);return 2;}

    scanf("%63s",w); scanf("%63s",w);                  // BEGIN Y
    double *yh=(double*)malloc(NY*8);
    for(int i=0;i<NY;i++){yh[i]=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                  // END Y
    scanf("%63s",w); scanf("%63s",w);                  // BEGIN FD
    double *FDg=(double*)malloc(10*8);
    for(int a=0;a<10;a++){FDg[a]=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                  // END FD
    scanf("%63s",w); scanf("%63s",w);                  // BEGIN HTW
    double2 *htw=(double2*)malloc(6*16);
    for(int a=0;a<6;a++){htw[a].x=bits2d();htw[a].y=bits2d();}
    scanf("%63s",w); scanf("%63s",w);                  // END HTW
    scanf("%63s",w); double muw0=bits2d();             // "MUW0"
    scanf("%63s",w); double muw1=bits2d();             // "MUW1"
    scanf("%63s",w); double2 fy0; fy0.x=bits2d(); fy0.y=bits2d();   // "FY0"
    scanf("%63s",w); double2 fyn; fyn.x=bits2d(); fyn.y=bits2d();   // "FYN"
    scanf("%63s",w); scanf("%63s",w);                  // BEGIN D0
    double2 d0g; d0g.x=bits2d(); d0g.y=bits2d();
    scanf("%63s",w); scanf("%63s",w);                  // END D0
    scanf("%63s",w); scanf("%63s",w);                  // BEGIN D1
    double2 d1g; d1g.x=bits2d(); d1g.y=bits2d();
    scanf("%63s",w); scanf("%63s",w);                  // END D1

    // device
    double *dy,*dFD; double2 *dhtw,*ddout,*dtdbg;
    cudaMalloc(&dy,NY*8); cudaMalloc(&dFD,10*8); cudaMalloc(&dhtw,6*16);
    cudaMalloc(&ddout,2*16); cudaMalloc(&dtdbg,16);
    cudaMemcpy(dy,yh,NY*8,cudaMemcpyHostToDevice);
    cudaMemcpy(dhtw,htw,6*16,cudaMemcpyHostToDevice);
    wall_rows_k<<<1,1>>>(dy,dhtw,muw0,muw1,fy0,fyn,
                         K,(int)upz,dFD,ddout,dtdbg);
    cudaDeviceSynchronize();
    double *FDh=(double*)malloc(10*8); double2 *dh=(double2*)malloc(2*16);
    double2 th; 
    cudaMemcpy(FDh,dFD,10*8,cudaMemcpyDeviceToHost);
    cudaMemcpy(dh,ddout,2*16,cudaMemcpyDeviceToHost);
    cudaMemcpy(&th,dtdbg,16,cudaMemcpyDeviceToHost);

    unsigned long long a,b2; int bad;
    // G-C2a: FD coefficient bits
    bad=0; for(int q=0;q<10;q++){ memcpy(&a,&FDh[q],8); memcpy(&b2,&FDg[q],8);
      if(a!=b2){bad++;} }
    gate(tag,"G-C2a fd_wall_rows bits",bad==0);
    // G-C2b: d0 bits
    bad=0; memcpy(&a,&dh[0].x,8); memcpy(&b2,&d0g.x,8); if(a!=b2){bad++;}
    memcpy(&a,&dh[0].y,8); memcpy(&b2,&d0g.y,8); if(a!=b2){bad++;}
    gate(tag,"G-C2b d0 bits",bad==0);
    // G-C2c: d1 bits
    bad=0; memcpy(&a,&dh[1].x,8); memcpy(&b2,&d1g.x,8); if(a!=b2){bad++;}
    memcpy(&a,&dh[1].y,8); memcpy(&b2,&d1g.y,8); if(a!=b2){bad++;}
    gate(tag,"G-C2c d1 bits",bad==0);
    // G-C2d: k=0 structural (-ik*mu*sum exactly annihilated)
    if(K==0.0){
      gate(tag,"G-C2d k=0 annihilated",(th.x==0.0&&th.y==0.0));
    }

    free(yh);free(FDg);free(htw);free(FDh);free(dh);
    cudaFree(dy);cudaFree(dFD);cudaFree(dhtw);
    cudaFree(ddout);cudaFree(dtdbg);
  }
  printf("SUMMARY pass=%d fail=%d\n",cnt_pass,cnt_fail);
  return cnt_fail;
}
