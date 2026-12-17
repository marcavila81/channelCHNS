// mod_v2e.cu — V2-E Stage 2 fix round (branch v2e): SAVS (fixed s_bar) / S0 CH
// stepper + energy meter. BASE mode (V2E_MODE=0) leaves every solver code path
// untouched (S_V==s_c by preprocessor -> bit-identical to production).
// SAVS: S_V=s_bar (compile-time) in the CH bands; mu = s_bar*c - Cn^2 Lap c +
// eta*(f'(c^n)-s_bar*c^n); r^2 = <1/4(c^2-1)^2 - s_bar c^2/2, 1>_flat + c0c,
// c0c = Vdom*(s_bar^2+2 s_bar)/4 + 1. r and both eta inner products share the
// SAME flat/Parseval convention (IPSCALE) — consistency is the requirement.
#include "head.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

__device__ float g_v2e_s0 = 0.0f;   // S0: per-step stabilization value (device)

static float  *wrow_d=0;                       // dy trapezoid weights (NY)
static float  *scrA=0;                         // reduction scratch, NFULL floats
static float2 *g_p0=0;                         // physical padded scratch (pot/r^2)
static float2 *g_fps=0;                        // f'(c^n) packed spectral
float2 *g_v2e_rhs1=0,*g_v2e_c0b=0,*g_v2e_c1b=0,*g_v2e_th1=0;
static float2 *g_zbcT=0,*g_zbcC=0;
static float2 *g_conv=0,*g_g0=0;
static double g_r=1.0; static int g_r_init=0;
double *g_v2e_k0rc1=0;                     // device: c1-solve k=0 f64 rhs (SAVS)
static float *g_k0f=0;                      // device: 4-byte k=0 sum scratch
static double g_eta=1.0; static float g_s0h=(float)s_c; static int g_step=0, g_savp_step=0;
static char   g_out[300]="";
static FILE  *g_v2e_file=0;

#define V2E_NFULL ((size_t)NY*NXP*2*NZP)
#define V2E_NSPECF ((size_t)NY*NX*NZ*2)
#define V2E_VOL  ((double)LX/(double)NXP*(double)LZ/(double)(2*NZP-2))
// flat spectral inner product scale: sum_spec Re(a conj b) * VOL / Nspec
#define V2E_IPSCALE (V2E_VOL/(double)V2E_NSPECF)

static __global__ void v2e_fp_k(float *o,const float *c){
  size_t k=(size_t)blockIdx.x*blockDim.x+threadIdx.x; int i=blockIdx.y;
  if(k>=(size_t)2*NXP*NZP||i>=NY) return; size_t h=(size_t)i*2*NXP*NZP+k;
  float cc=c[h]; o[h]=cc*cc*cc-(1.0f+s_bar)*cc; }   // SAVS g = f'(c) - s_bar*c
static __global__ void v2e_pot_k(float *s,const float *c,const float *w){
  size_t k=(size_t)blockIdx.x*blockDim.x+threadIdx.x; int i=blockIdx.y;
  if(k>=(size_t)2*NXP*NZP||i>=NY) return; size_t h=(size_t)i*2*NXP*NZP+k;
  float cc=c[h]; float e=0.25f*(cc*cc-1.0f)*(cc*cc-1.0f); s[h]=e*w[i]; }
static __global__ void v2e_sav_k(float *s,const float *c){
  size_t k=(size_t)blockIdx.x*blockDim.x+threadIdx.x; int i=blockIdx.y;
  if(k>=(size_t)2*NXP*NZP||i>=NY) return; size_t h=(size_t)i*2*NXP*NZP+k;
  float cc=c[h]; float e=0.25f*(cc*cc-1.0f)*(cc*cc-1.0f)-0.5f*s_bar*cc*cc; s[h]=e; }
static __global__ void v2e_k0sumP_k(const float *spec,float *out){  // packed (NX*NZ) layout
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=NY) return;
  atomicAdd(out,((const float2*)spec)[(size_t)i*NX*NZ].x); }
static __global__ void v2e_k0c1_k(const float2 *rhs1,double *k0){   // c1 rhs k=0 column -> f64
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=NY) return;
  k0[i]=(double)rhs1[(size_t)i*NX*NZ].x; }   // packed float2 layout: k=0 of row i at i*NX*NZ
static __global__ void v2e_c2_k(float *s,const float *c){
  size_t k=(size_t)blockIdx.x*blockDim.x+threadIdx.x; int i=blockIdx.y;
  if(k>=(size_t)2*NXP*NZP||i>=NY) return; size_t h=(size_t)i*2*NXP*NZP+k;
  float cc=c[h]; s[h]=3.0f*cc*cc-1.0f; }
static __global__ void v2e_scale_k(float2 *b,float s){
  int k=blockIdx.x*blockDim.x+threadIdx.x; int i=blockIdx.y;
  if(k>=NX*NZ||i>=NY) return; int h=i*NX*NZ+k;
  b[h].x*=s; b[h].y*=s; }
static __global__ void v2e_combine_k(float2 *ch,const float2 *c0,const float2 *c1,float eta){
  int k=blockIdx.x*blockDim.x+threadIdx.x; int i=blockIdx.y;
  if(k>=NX*NZ||i>=NY) return; int h=i*NX*NZ+k;
  ch[h].x=c0[h].x+eta*c1[h].x; ch[h].y=c0[h].y+eta*c1[h].y; }
static __global__ void v2e_pix_k(float *sc,const float2 *f){
  int k=blockIdx.x*blockDim.x+threadIdx.x; int i=blockIdx.y;
  if(k>=NX*NZ||i>=NY) return; int ix=k/NZ; int h=i*NX*NZ+k;
  float2 v=f[h]; atomicAdd(&sc[ix],(float)(v.x*v.x+v.y*v.y)); }
static double v2e_sasum(const float *a,int N){
  cublasHandle_t h=getCublasHandle(); float r=0.0f;
  cublasCheck(cublasSasum(h,N,a,1,&r),"v2eSasum"); return (double)r; }
static double v2e_sdot(const float *a,const float *b,int N){
  cublasHandle_t h=getCublasHandle(); float r=0.0f;
  cublasCheck(cublasSdot(h,N,a,1,b,1,&r),"v2eSdot"); return (double)r; }

void setV2E(double *y_h){
  float *wrow=(float*)malloc(NY*sizeof(float));
  wrow[0]=0.5f*(float)(y_h[1]-y_h[0]); wrow[NY-1]=0.5f*(float)(y_h[NY-1]-y_h[NY-2]);
  for(int i=1;i<NY-1;i++) wrow[i]=0.5f*(float)(y_h[i+1]-y_h[i-1]);
  CHECK_CUDART(cudaMalloc(&wrow_d,NY*sizeof(float)));
  CHECK_CUDART(cudaMemcpy(wrow_d,wrow,NY*sizeof(float),cudaMemcpyHostToDevice));
  free(wrow);
  snprintf(g_out,sizeof(g_out),"%s",OUT);
  size_t spsz=(size_t)NY*NX*NZ*sizeof(float2);
#if V2E_MODE==1
  CHECK_CUDART(cudaMalloc(&g_fps,spsz));
  CHECK_CUDART(cudaMalloc(&g_v2e_k0rc1,NY*sizeof(double)));
  CHECK_CUDART(cudaMalloc(&g_k0f,sizeof(float)));
  CHECK_CUDART(cudaMalloc(&g_v2e_rhs1,spsz)); CHECK_CUDART(cudaMalloc(&g_v2e_c0b,spsz));
  CHECK_CUDART(cudaMalloc(&g_v2e_c1b,spsz));  CHECK_CUDART(cudaMalloc(&g_v2e_th1,spsz));
  CHECK_CUDART(cudaMalloc(&g_zbcT,2*NX*NZ*sizeof(float2)));
  CHECK_CUDART(cudaMalloc(&g_zbcC,2*NX*NZ*sizeof(float2)));
  CHECK_CUDART(cudaMemset(g_zbcT,0,2*NX*NZ*sizeof(float2)));
  CHECK_CUDART(cudaMemset(g_zbcC,0,2*NX*NZ*sizeof(float2)));
  CHECK_CUDART(cudaMalloc(&scrA,V2E_NFULL*sizeof(float)));   // r^2 potential at init
  CHECK_CUDART(cudaMalloc(&g_p0,(size_t)NY*NXP*NZP*sizeof(float2)));
#endif
#if V2E_ENERGY
  CHECK_CUDART(cudaMalloc(&g_conv,spsz));
  CHECK_CUDART(cudaMalloc(&g_g0,spsz));
  #if V2E_MODE!=1
  CHECK_CUDART(cudaMalloc(&scrA,V2E_NFULL*sizeof(float)));
  CHECK_CUDART(cudaMalloc(&g_p0,(size_t)NY*NXP*NZP*sizeof(float2)));
  CHECK_CUDART(cudaMalloc(&g_k0f,sizeof(float)));
  #endif
  { char fn[600]; snprintf(fn,sizeof(fn),"%sdiag_v2e.txt",g_out);
    g_v2e_file=fopen(fn,"w");
    if(g_v2e_file) fprintf(g_v2e_file,
      "# V2E meter: one row per step: step t E r eta s0 exch(-dt*Pe*<conv,th>, flat spectral) mean_c\n");
  }
#endif
  return;
}

float2 *v2e_zbcT(void){ return g_zbcT; }
float2 *v2e_zbcC(void){ return g_zbcC; }

void v2e_set_rhs1(float2 *rhc){
  copyBuffer(g_v2e_rhs1,rhc);
  dim3 b(block_size),g((NX*NZ+block_size-1)/block_size,1,1); g.y=NY;
  v2e_scale_k<<<g,b>>>(g_v2e_rhs1,float(1.0/Pe));
  // SAVS second k0rc: the c1 solve's OWN k=0 column, assembled in f64
  {dim3 g1((NY+block_size-1)/block_size,1,1);
   v2e_k0c1_k<<<g1,block_size>>>(g_v2e_rhs1,g_v2e_k0rc1);}
  return; }

// stash f'(c^n) as PACKED SPECTRAL (flat): physical fp -> fft -> padBackward
void v2e_stash_fpc(float2 *c_p){
  dim3 b(block_size),g((2*NXP*NZP+block_size-1)/block_size,1,1); g.y=NY;
  v2e_fp_k<<<g,b>>>((float*)g_p0,(const float*)c_p);
  fftForward(g_p0); padBackward(g_fps,g_p0); return; }

void v2e_stash_conv(float2 *aux1){ copyBuffer(g_conv,aux1); return; }

// r from the IC (startup), SAVS scalar in the SAME flat/Parseval convention as
// the eta inner products: r^2 = <e,1>_flat + c0c, e = 1/4(c^2-1)^2 - s_bar c^2/2,
// c0c = Vdom*(s_bar^2+2 s_bar)/4 + 1 (r^2 > 0 by construction). With the
// unnormalized R2C, <e,1>_flat = IPSCALE * NX*NZ * sum_y Re(e_hat[y,k=0]).
void v2e_r_init(float2 *c_p){
  if(g_r_init) return;
  dim3 b(block_size),g((2*NXP*NZP+block_size-1)/block_size,1,1); g.y=NY;
  v2e_sav_k<<<g,b>>>(scrA,(const float*)c_p);       // c_p is padded physical here
  fftForward((float2*)scrA);                        // padded spectral e
  padBackward(g_p0,(float2*)scrA);                  // packed spectral e (k=0 exact)
  CHECK_CUDART(cudaMemset(g_k0f,0,sizeof(float)));
  {dim3 g1((NY+block_size-1)/block_size,1,1);
   v2e_k0sumP_k<<<g1,block_size>>>((const float*)g_p0,g_k0f);}
  float h0=0.0f; CHECK_CUDART(cudaMemcpy(&h0,g_k0f,sizeof(float),cudaMemcpyDeviceToHost));
  double Vdom=(double)LX*(double)LY*(double)LZ;
  double c0c=Vdom*((double)s_bar*(double)s_bar+2.0*(double)s_bar)/4.0+1.0;
  double r2=V2E_IPSCALE*(double)h0+c0c;   // fftForward normalizes by 1/Np: ones_hat k=0 = 1
  g_r=(r2>0.0)?sqrt(r2):0.0; g_r_init=1; return; }
int v2e_r_inited(void){ return g_r_init; }

// SAVS affine combine: c^{n+1} = c0 + eta*c1,
// eta = [2 r^2 + <g, c0-c^n>] / [2 r^2 - <g, c1>],  g = f'(c^n) - s_bar*c^n,
// r^2 = <1/4(c^2-1)^2 - s_bar c^2/2, 1>_flat + c0c.  All flat/Parseval (IPSCALE).
float v2e_combine_eta(float2 *ch,float2 *c0b,float2 *c1b){
  dim3 bs(block_size),gs((NX*NZ+block_size-1)/block_size,1,1); gs.y=NY;
  int NS=(int)V2E_NSPECF; double sc=V2E_IPSCALE;
  double A0=v2e_sdot((const float*)g_fps,(const float*)c0b,NS)*sc;  // <fp,c0>
  double A1=v2e_sdot((const float*)g_fps,(const float*)ch ,NS)*sc;  // <fp,cn>
  double A2=v2e_sdot((const float*)g_fps,(const float*)c1b,NS)*sc;  // <fp,c1>
  double r2=g_r*g_r;
  double num=2.0*r2+(A0-A1), den=2.0*r2-A2;
  double eta=1.0;
  if(den>1e-300 && num/den>0.0) eta=num/den;
  else { eta=1.0; printf("\n V2E eta clamp at step %d (num=%.6e den=%.6e) -- eta=1\n",g_savp_step,num,den); fflush(stdout); }
  v2e_combine_k<<<gs,bs>>>(ch,c0b,c1b,(float)eta);
#if V1P2_PDIAG
  if(g_savp_step==0){
    float *sc=(float*)calloc(NX,sizeof(float));
    float *scd=0; CHECK_CUDART(cudaMalloc(&scd,NX*sizeof(float)));
    dim3 bs2(block_size),gs2((NX*NZ+block_size-1)/block_size,1,1); gs2.y=NY;
    CHECK_CUDART(cudaMemset(scd,0,NX*sizeof(float)));
    v2e_pix_k<<<gs2,bs2>>>(scd,c0b); CHECK_CUDART(cudaMemcpy(sc,scd,NX*sizeof(float),cudaMemcpyDeviceToHost));
    char fn[600]; snprintf(fn,sizeof(fn),"%spdiag_c0.txt",g_out); FILE *f=fopen(fn,"w");
    for(int ix=0;ix<NX;ix++) fprintf(f,"%d %.10g\n",ix,sc[ix]); fclose(f);
    CHECK_CUDART(cudaMemset(scd,0,NX*sizeof(float)));
    v2e_pix_k<<<gs2,bs2>>>(scd,c1b); CHECK_CUDART(cudaMemcpy(sc,scd,NX*sizeof(float),cudaMemcpyDeviceToHost));
    snprintf(fn,sizeof(fn),"%spdiag_c1.txt",g_out); f=fopen(fn,"w");
    for(int ix=0;ix<NX;ix++) fprintf(f,"%d %.10g\n",ix,sc[ix]); fclose(f);
    cudaFree(scd); free(sc);
  }
#endif
  g_r=eta*g_r; g_eta=eta; g_savp_step++;
  return (float)eta; }

// S0: per-step s0 = max(s_c, 0.5*max_cells|3c^2-1|)
void v2e_s0_update(float2 *c_p){
  dim3 b(block_size),g((2*NXP*NZP+block_size-1)/block_size,1,1); g.y=NY;
  v2e_c2_k<<<g,b>>>(scrA,(const float*)c_p);
  cublasHandle_t h=getCublasHandle(); int N=(int)V2E_NFULL, imax=0;
  cublasCheck(cublasIsamax(h,N,scrA,1,&imax),"v2eIsamax");
  float amax=0.0f; CHECK_CUDART(cudaMemcpy(&amax,scrA+(imax-1),sizeof(float),cudaMemcpyDeviceToHost));
  if(amax<0.0f) amax=-amax;
  float s0=(float)s_c; float cand=0.5f*amax; if(cand>s0) s0=cand;
  CHECK_CUDART(cudaMemcpyToSymbol(g_v2e_s0,&s0,sizeof(float)));
  g_s0h=s0; return; }
float v2e_s0_host(void){ return g_s0h; }

// Energy meter (all modes under V2E_ENERGY): one reduction per step, logged per step.
void v2e_meter(float2 *ch,float2 *th,float t){
  dim3 bp(block_size),gp((2*NXP*NZP+block_size-1)/block_size,1,1); gp.y=NY;
  dim3 bs(block_size),gs((NX*NZ+block_size-1)/block_size,1,1); gs.y=NY;
  padForward(g_p0,ch); fftBackward(g_p0);
  v2e_pot_k<<<gp,bp>>>(scrA,(const float*)g_p0,wrow_d);
  double pot=v2e_sasum(scrA,(int)V2E_NFULL)*V2E_VOL;
  int NS=(int)V2E_NSPECF; double g2=0.0;
  derivx(g_g0,ch); g2+=v2e_sdot((const float*)g_g0,(const float*)g_g0,NS);
  derivy(g_g0,ch); g2+=v2e_sdot((const float*)g_g0,(const float*)g_g0,NS);
  derivz(g_g0,ch); g2+=v2e_sdot((const float*)g_g0,(const float*)g_g0,NS);
  double E=pot+0.5*(double)(Cn*Cn)*g2*V2E_IPSCALE*V2E_NSPECF; // grad part flat spectral
  double exch=-(double)dt*(double)Pe*v2e_sdot((const float*)g_conv,(const float*)th,NS)*V2E_IPSCALE;
  CHECK_CUDART(cudaMemset(g_k0f,0,sizeof(float)));
  {dim3 g1((NY+block_size-1)/block_size,1,1);
   v2e_k0sumP_k<<<g1,block_size>>>((const float*)ch,g_k0f);}
  float h0=0.0f; CHECK_CUDART(cudaMemcpy(&h0,g_k0f,sizeof(float),cudaMemcpyDeviceToHost));
  double mean_c=(double)h0/(double)NY;   // normalized R2C: k=0 of a row = row mean
  if(g_v2e_file){
    fprintf(g_v2e_file,"%d %.8e %.10e %.17g %.17g %.8e %.8e %.17g\n",
            g_step,(double)t,E,g_r,g_eta,g_s0h,exch,mean_c);
    fflush(g_v2e_file);
  }
  g_step++;
  return; }
