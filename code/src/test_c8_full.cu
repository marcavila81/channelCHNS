/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- C8 GATE TEST: the composed step at PRODUCTION WIDTH
//                     (all NX*NZ = 33,024 spectral modes), offset-launching
//                     the SIX CERTIFIED MODULES UNMODIFIED per mode (pin_c8.md
//                     v2 2ccdda89, convention 4 DP1 amendment; canvas sec 21).
//                     No new map kernel exists in C8. Test-side helper kernels
//                     (I/O glue only, NOT the map): gen_k (pin conv-6 input
//                     field of record, exact splitmix64), comb_k (the state
//                     combos ct/ut/vt/ht/hy, literal float*complex then sub),
//                     scat_ck (c/cm column scatter), quant_k (fp32 arm:
//                     double->float->double), cmp8_k (end-state vs golden),
//                     pivmin5_k/pivmin13_k (G-C8g running minima).
//                     GATE INVENTORY (MECHANIZED, count formula; the C7
//                     erratum discipline - count = sites x multiplicities,
//                     never prose). FIDELITY NOTES: (i) the v3 dump carries
//                     BF_COMM_C as a REAL vector (run_cd base_fields returns
//                     a real coefficient; the C7 dump wrapped it complex with
//                     zero imag) - parsed real, uploaded as complex(c,+0.0),
//                     which is bit-identical to the mirror's float*complex;
//                     (ii) gen_inputs applies the K2==0 constraint reduction
//                     (v:=0, vm:=0) BEFORE the combos and the end state,
//                     exactly the mirror's make_step order, so the end
//                     state's v channel is zeros at k=0 as mirrored;
//        STEP0 (1): G-C8z sha256 selftest (FIPS vector "abc") + frozen-
//        scalar cross-check: the hex-initialized constants (UP/CN2/FAC_TH0/
//        F1_TH/FAC_CH0/G0DT/DT) must be BIT-EQUAL to the run_cd formulas
//        computed in-test; they are anchored downstream by every stage gate
//        that consumes them.
//        G-C8a (1): GLOBAL mode-rule table - host rule (pin conv 1) bit-equal
//        to c8_mode_table.bin for all 33,024 modes (6 doubles each).
//        G-C8b (1): GLOBAL input generation - device gen_k columns bit-equal
//        to the dump IN_* on all 24 probe units AND the 4 CTRLUNIT sentinel
//        IN_* (modes 33024..33027), all 8 channels.
//        G-C8c (4): GLOBAL positive-control family - the four certified
//        units re-run through the offset-launch path on hash sentinel states,
//        end states bit-equal to CTRLUNIT OUT_* (pin AMENDMENT 2).
//        G-C8e (280 = 27 x 8 full-probe units + 4 x 16 remaining probes):
//        per-stage bit gates. Full probes (m in {0, 1, 129, 16640} per
//        config): PHI FX FY NC RC R1 TH R2 RHS2 PQY2 (10) + the common
//        CN1 UN VN PN (4) + B BU BV (3) + combine CT UT VT HT HY (5) +
//        factors LUTH LUCH LUV (3) + MINPIV (4 systems, bit) + PQPATH (1).
//        Remaining probes (16): CN1 UN VN PN (4).
//        G-C8f (4 = 2 ix==0 probe modes x 2 configs): the kx=0 class bit
//        audit - FX VALUE exactly 0.0 at every row AND FX bits bit-equal to
//        the mirror golden (G-C7n pattern generalized; the all-129-mode
//        mirror audit is runner-side in the full run).
//        G-C8d (66,048 mode flags, counted in modes_pass/modes_fail, NOT in
//        the gate counters): per-mode end-state 8 channels bit-equal vs
//        c8_golden.bin (device cmp8_k vs the uploaded goldens; per-mode
//        flag; first-mismatch detail on FAIL only).
//        G-C8g (1): banded-nopivot conditioning - running min |pivot| over
//        ALL main-loop modes of LUth/LUch/LUv (pivmin5_k on the stored
//        factor sets) and PQ (pivmin13_k on PQ_solve_k's LU_dbg diagonal,
//        band offset 6), each >= 1e-8 (the Solve2F dense contingency never
//        triggers iff minpiv >= 1e-8).
//        G-C8h: fp32 arm REPORT ONLY (pin conv 9, measurement, cannot fail):
//        per FP32UNIT, INQ bit-compare (device quantizer) + device-vs-mirror
//        max rel dev per channel on the quantized-input pipeline (expected
//        exactly 0 given G-C8e's bit-exact pipeline; the quantization
//        SENSITIVITY measurement itself is mirror-internal CTRL-2 in
//        run_golden_c8_out.txt).
//        TOTAL printed gates: 292 = 1 STEP0 + 1 G-C8a + 1 G-C8b + 4 G-C8c
//        + 280 G-C8e + 4 G-C8f + 1 G-C8g; G-C8d's 66,048 mode flags are
//        counted separately. SUMMARY: pass=292 fail=0 modes_pass=66048
//        modes_fail=0, zero first-mismatch lines, exit 0.
//        Pin AMENDMENT 2 (C7 56/58 erratum) RIDES THIS STAGE'S COMMIT
//        (pin_c8.md sec 4); test_c7_fc.cu stays as-certified (sha d64c26c8).
// ERRATUM CONTEXT:---- pin_c7.md/test_c7_fc.cu header line 23 state 58
//        gates; the certified C7 inventory is 56 (2 global + 13x4 units +
//        2 structural; root cause: G-C7n counted as if on all four units).
//        Adjudicated 2026-12-23: certify at 56/0, no reissue.
// RUNNER v3 NOTE:----- the v2 runner dump had four pre-ship format defects,
//        fixed before any test code existed (disclosed; runner sha
//        9a723155... supersedes 41a5c820...; CTRL-1 4/4 re-validated GREEN,
//        CTRL-2 measurement identical): lowercase channel tags (unwritable
//        in a parse walk), trace['HT'] carrying hy, PQY2 dropped from the
//        trace set, MINPIV/PQPATH/GLOBAL/CTRLUNITS markers not in C7
//        BEGIN/END form.
// LU1f/LU2f:---------- re-factored exactly as in C7 (G-C7p/G-C7q pattern);
//        the C8 dump carries no LU1G/LU2G (the mirror factors per call), so
//        these are pinned transitively by every d1/d2-consuming stage gate.
// BUILD: ----------- nvcc -fmad=false -O2 -DNY=257 -DNX=256 -DNZ=129
//          test_c8_full.cu mod_fc.cu mod_ch.cu mod_nsvel.cu mod_deriv3.cu
//          mod_wall.cu mod_pq.cu -o test_c8_full -I. -arch=<sm of the card>
//         (the C7 SEVEN-TU command with this file; NO new module TU.
//          SECTION PARSER: IN-MEMORY cursor walk (the C7 v1 streaming-desync
//          lesson), two token pairs per BEGIN/END boundary, parse walk
//          annotated tag-by-tag for parse_order_check.py. DECLARATIONS
//          BEFORE USE: decl_order_check.py enforced from the first write.)
// RUN:   ----------- ./test_c8_full c8_mode_table.bin c8_golden.bin \
//                       <golden_sha256> <modetable_sha256> < c8_probe_dump.txt
//         (the goldens are STORED ARTIFACTS OF RECORD per pin_c8.md
//          AMENDMENT 6: generated under the server CPython 3.12.14 build,
//          registered shas compiled in below; the test asserts both sha256s
//          against the REGISTERED constants before comparing — an argument
//          digest that differs from the registered constant FATALs first.
//          The gate consumes the stored artifact and NEVER regenerates
//          references; absent/mismatched artifact = STOP, fail-closed.)
// VERDICT:--------- one line per gate (plus one line per mode for G-C8d)
//        + SUMMARY; exit = gate fails + mode fails.
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
#include"head.h"
#include<string.h>
#include<stdlib.h>
#include<stdio.h>
#include<math.h>

/* ---- REGISTERED GOLDENS OF RECORD (pin_c8.md AMENDMENT 6, 2026-12-30;
   ledger 530). Stored artifacts; the gate CONSUMES them and NEVER
   regenerates references (anchor policy A1-A4). Absent or sha-mismatched
   artifact = STOP, fail-closed; no fallback, no on-the-fly regeneration. ---- */
static const char REG_GOLDEN_SHA[]=
  "438f28a79597c9f42fd4b15ce6e88768ec435b718da97347dee15d837c9a2442";
static const char REG_MODETABLE_SHA[]=
  "2362207cada645677c282a536bc117332908c06df4e7b19f36a62141cc8e023d";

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
/* v2: assembler externs (defined extern "C" __global__ in mod_ch.cu /
   mod_nsvel.cu; signatures verbatim from the mod sources) */
extern "C" __global__ void assemth_k(double *M,const double *LH2,const double *RH2,const double *FD,double k2,double fac0,double f1);
extern "C" __global__ void assemch_k(double *M,const double *LH2,const double *RH2,const double *FD,double k2,double fac_ch0);
extern "C" __global__ void mv_assem5_k(double *MV,const double *LH2,const double *RH2,const double *rho,const double *mu,double K2,double g0dt);

/* frozen scalars of record (run_cd formulas, hex-initialized; derivation in
   run_cd.py lines 41-53 with p2c_compact PARAMS: Cn=0.025, d_im=1.0,
   DT=5e-5, G0=1.5, WE=20.0; UP=0.75*sqrt(2)/(Cn*WE), CN2=Cn*Cn,
   F1_TH=(D_IM/PE)*Cn^2, FAC_TH0=-(D_IM/PE)*(S_CS/2), FAC_CH0=G_C, PE=3/Cn,
   S_C=2*Cn*sqrt(PE/(D_IM*DT)), S_CS=S_C*sqrt(1.5), G0DT=G0/DT) */
/* v2: re-encoded as exact hex-floats. The v1 spellings (raw pattern + p+0)
   are C hex-floats denoting the INTEGER value of the pattern, not the double
   with that bit pattern; each v2 spelling decodes bit-exactly to the v1
   pattern (author-side round-trip asserted at pre-ship). */
static const double UP_C   = 0x1.0f876ccdf6cdap+1;
static const double CN2_C  = 0x1.47ae147ae147cp-11;
static const double FTH0_C = -0x1.94c583ada5b52p-2;
static const double F1TH_C = 0x1.5d867c3ece2a6p-18;
static const double FCH0_C = -0x1.2876a9f1aede2p+16;
static const double G0DT_C = 0x1.d4c0000000000p+14;
static const double DT_C   = 5e-5;

/* ---- test-side helper kernels (I/O glue; NOT map code) ---- */

__device__ static unsigned long long mix64(unsigned long long z){
  z^=z>>30; z*=0xBF58476D1CE4E5B9ull;
  z^=z>>27; z*=0x94D049BB133111EBull;
  z^=z>>31; return z;
}

/* pin conv-6 input field of record: one (g,m,ch,i) element, EXACT order */
__global__ void gen_k(double2 *out,unsigned long long m,int g){
  int t=blockIdx.x*blockDim.x+threadIdx.x;
  if(t>=8*NY) return;
  int ch=t/NY, i=t%NY;
  unsigned long long x0=(m<<40)^(((unsigned long long)(ch+8*g))<<32)
                       ^(unsigned long long)i;
  unsigned long long s1=x0+0x9E3779B97F4A7C15ull;
  unsigned long long hr=mix64(s1);
  unsigned long long s2=s1+0x9E3779B97F4A7C15ull;
  unsigned long long hi=mix64(s2);
  /* amp2[ch]=2.0*amp[ch] (the x2 is exact, so these literals ARE 2.0*amp
     bit-for-bit); amp=[.10,.05,.02,.05,.10,.05,.02,.05] */
  const double amp2[8]={0.2,0.1,0.04,0.1,0.2,0.1,0.04,0.1};
  double re=(double)(unsigned long long)(hr>>11)*0x1.0p-53;
  re=re-0.5; re=re*amp2[ch];
  double im=(double)(unsigned long long)(hi>>11)*0x1.0p-53;
  im=im-0.5; im=im*amp2[ch];
  out[t]=make_double2(re,im);
}

/* state combos (literal float*complex then complex sub, mirror order):
   ct=2c-cm; ut=2u-um; vt=2v-vm; ht=2u-0.5um; hy=2v-0.5vm */
__global__ void comb_k(double2 *ct,double2 *ut,double2 *vt,double2 *ht,
                       double2 *hy,const double2 *raw){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=NY) return;
  size_t S=(size_t)NX*NZ;
  double2 c=raw[0*NY+i],u=raw[1*NY+i],v=raw[2*NY+i];
  double2 cm=raw[4*NY+i],um=raw[5*NY+i],vm=raw[6*NY+i];
  double2 p,q;
  p.x=2.0*c.x-0.0*c.y; p.y=2.0*c.y+0.0*c.x;
  q.x=cm.x; q.y=cm.y;
  ct[i*S].x=p.x-q.x; ct[i*S].y=p.y-q.y;
  p.x=2.0*u.x-0.0*u.y; p.y=2.0*u.y+0.0*u.x;
  q.x=um.x; q.y=um.y;
  ut[i*S].x=p.x-q.x; ut[i*S].y=p.y-q.y;
  p.x=2.0*v.x-0.0*v.y; p.y=2.0*v.y+0.0*v.x;
  q.x=vm.x; q.y=vm.y;
  vt[i*S].x=p.x-q.x; vt[i*S].y=p.y-q.y;
  p.x=2.0*u.x-0.0*u.y; p.y=2.0*u.y+0.0*u.x;
  q.x=0.5*um.x-0.0*um.y; q.y=0.5*um.y+0.0*um.x;
  ht[i*S].x=p.x-q.x; ht[i*S].y=p.y-q.y;
  p.x=2.0*v.x-0.0*v.y; p.y=2.0*v.y+0.0*v.x;
  q.x=0.5*vm.x-0.0*vm.y; q.y=0.5*vm.y+0.0*vm.x;
  hy[i*S].x=p.x-q.x; hy[i*S].y=p.y-q.y;
}

/* c (ch0) and cm (ch4) into column layout for rc_k */
__global__ void scat_ck(double2 *cS,double2 *cmS,const double2 *raw){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=NY) return;
  size_t S=(size_t)NX*NZ;
  cS[i*S]=raw[0*NY+i];
  cmS[i*S]=raw[4*NY+i];
}

/* fp32 arm: exact double->float->double round trip, componentwise */
__global__ void quant_k(double2 *out,const double2 *in){
  int t=blockIdx.x*blockDim.x+threadIdx.x;
  if(t>=8*NY) return;
  out[t]=make_double2((double)(float)in[t].x,(double)(float)in[t].y);
}

/* end-state compare vs golden slice; end channels are
   [cn1,un,vn,Pn | c,u,v,P] with c/u/v/P read from the raw input buffer */
__global__ void cmp8_k(const double2 *cn1,const double2 *un,const double2 *vn,
    const double2 *Pn,const double2 *raw,const double2
    *golden,int *flag,int *fmm_idx){
  int t=blockIdx.x*blockDim.x+threadIdx.x;
  if(t>=8*NY) return;
  int ch=t/NY, i=t%NY;
  double2 got;
  size_t S=(size_t)NX*NZ;
  if(ch==0){ got=cn1[i*S]; }
  else if(ch==1){ got=un[i*S]; }
  else if(ch==2){ got=vn[i*S]; }
  else if(ch==3){ got=Pn[i*S]; }
  else{ got=raw[(ch-4)*NY+i]; }
  double2 ref=golden[(size_t)ch*NY+i];
  unsigned long long a,b,c,d;
  memcpy(&a,&got.x,8); memcpy(&b,&got.y,8);
  memcpy(&c,&ref.x,8); memcpy(&d,&ref.y,8);
  if(a!=c||b!=d){
    atomicExch(flag,1);
    atomicMin(fmm_idx,(int)t);
  }
}

/* running min |diag| of a 5-slot factor set (diag at slot 2) */
__global__ void pivmin5_k(const double *LU,unsigned long long *minbits){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=NY) return;
  double a=fabs(LU[i*5+2]);
  unsigned long long b; memcpy(&b,&a,8);
  atomicMin(minbits,b);
}

/* running min |diag| of the PQ LU (13-slot bands, diag at d=6) */
__global__ void pivmin13_k(const double *LU,unsigned long long *minbits){
  int r=blockIdx.x*blockDim.x+threadIdx.x;
  if(r>=2*NY) return;
  double a=fabs(LU[r*13+6]);
  unsigned long long b; memcpy(&b,&a,8);
  atomicMin(minbits,b);
}

/* ---- host sha256 (transport gate; FIPS 180-4) ---- */
static const unsigned int SK[64]={
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,
0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,
0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,
0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,
0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,
0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,
0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,
0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,
0xc67178f2};
typedef struct { unsigned int h[8]; unsigned long long len;
                 unsigned char buf[64]; size_t bl; } SHC;
static unsigned int rotr(unsigned int x,int n){ return (x>>n)|(x<<(32-n)); }
static void sha_block(SHC *s,const unsigned char *p){
  unsigned int wv[64],a,b,c,d,e,f,g,h,t1,t2; int i;
  for(i=0;i<16;i++) wv[i]=((unsigned int)p[4*i]<<24)|((unsigned int)p[4*i+1]<<16)
                        |((unsigned int)p[4*i+2]<<8)|(unsigned int)p[4*i+3];
  for(i=16;i<64;i++){
    unsigned int s0=rotr(wv[i-15],7)^rotr(wv[i-15],18)^(wv[i-15]>>3);
    unsigned int s1=rotr(wv[i-2],17)^rotr(wv[i-2],19)^(wv[i-2]>>10);
    wv[i]=wv[i-16]+s0+wv[i-7]+s1;
  }
  a=s->h[0];b=s->h[1];c=s->h[2];d=s->h[3];
  e=s->h[4];f=s->h[5];g=s->h[6];h=s->h[7];
  for(i=0;i<64;i++){
    unsigned int B1=rotr(e,6)^rotr(e,11)^rotr(e,25);
    unsigned int chj=(e&f)^((~e)&g);
    t1=h+B1+chj+SK[i]+wv[i];
    unsigned int B0=rotr(a,2)^rotr(a,13)^rotr(a,22);
    unsigned int mj=(a&b)^(a&c)^(b&c);
    t2=B0+mj;
    h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
  }
  s->h[0]+=a;s->h[1]+=b;s->h[2]+=c;s->h[3]+=d;
  s->h[4]+=e;s->h[5]+=f;s->h[6]+=g;s->h[7]+=h;
}
static void sha_init(SHC *s){
  s->h[0]=0x6a09e667;s->h[1]=0xbb67ae85;s->h[2]=0x3c6ef372;s->h[3]=0xa54ff53a;
  s->h[4]=0x510e527f;s->h[5]=0x9b05688c;s->h[6]=0x1f83d9ab;s->h[7]=0x5be0cd19;
  s->len=0; s->bl=0;
}
static void sha_feed(SHC *s,const unsigned char *p,size_t n){
  while(n>0){
    size_t take=64-s->bl; if(take>n) take=n;
    memcpy(s->buf+s->bl,p,take); s->bl+=take; p+=take; n-=take;
    if(s->bl==64){ sha_block(s,s->buf); s->bl=0; }
  }
}
static void sha_update(SHC *s,const unsigned char *p,size_t n){
  s->len+=n;
  sha_feed(s,p,n);
}
static void sha_final(SHC *s,unsigned char out[32]){
  unsigned long long bits=s->len*8ull;
  unsigned char pad[72]; size_t padlen,i;
  const unsigned char *pp;
  pad[0]=0x80; padlen=1;
  while((s->bl+padlen)%64!=56) pad[padlen++]=0;
  for(i=0;i<8;i++) pad[padlen+7-i]=(unsigned char)((bits>>(8*i))&0xff);
  padlen+=8;
  pp=pad;
  while(padlen>0){
    size_t take=64-s->bl; if(take>padlen) take=padlen;
    memcpy(s->buf+s->bl,pp,take); s->bl+=take; pp+=take; padlen-=take;
    if(s->bl==64){ sha_block(s,s->buf); s->bl=0; }
  }
  for(i=0;i<8;i++){
    out[i*4+0]=(unsigned char)((s->h[i]>>24)&0xff);
    out[i*4+1]=(unsigned char)((s->h[i]>>16)&0xff);
    out[i*4+2]=(unsigned char)((s->h[i]>>8)&0xff);
    out[i*4+3]=(unsigned char)(s->h[i]&0xff);
  }
}
static void sha_hexstr(const unsigned char *dg,char *out){
  static const char *hx="0123456789abcdef"; int i;
  for(i=0;i<32;i++){ out[i*2]=hx[dg[i]>>4]; out[i*2+1]=hx[dg[i]&0xf]; }
  out[64]=0;
}
static void sha_file_hex(const char *path,char *out){
  static unsigned char chunk[1<<20];
  FILE *fp=fopen(path,"rb");
  SHC sc; unsigned char dg[32]; size_t got;
  if(!fp){ printf("  FATAL: cannot open %s\n",path); exit(2); }
  sha_init(&sc);
  while((got=fread(chunk,1,sizeof(chunk),fp))>0){ sha_update(&sc,chunk,got); }
  fclose(fp);
  sha_final(&sc,dg);
  sha_hexstr(dg,out);
}

// ==== HOSTPARSE-BEGIN ====
/* in-memory dump parser (C7 v1 lesson: no streaming desync possible; the
   walk below is annotated tag-by-tag for parse_order_check.py) */
static char *PB; static size_t PL,PC;
static int next_tok(char *w){
  while(PC<PL&&(PB[PC]==' '||PB[PC]=='\n'||PB[PC]=='\r'||PB[PC]=='\t')) PC++;
  if(PC>=PL){ w[0]=0; return 0; }
  int n=0;
  while(PC<PL&&!(PB[PC]==' '||PB[PC]=='\n'||PB[PC]=='\r'||PB[PC]=='\t')){
    if(n<63) w[n++]=PB[PC]; PC++; }
  w[n]=0; return 1;
}
static int peek_tok(char *w){ size_t sv=PC; int r=next_tok(w); PC=sv; return r; }
static void expect_tok(const char *s){
  char w[64];
  if(!next_tok(w)||strcmp(w,s)!=0){
    printf("  FATAL: parse expected '%s' got '%s'\n",s,w); exit(2); }
}
/* one 16-hex-digit group -> double bit pattern (exactly 16 digits, so
   strtoull cannot saturate) */
static double hex16(const char *p){
  char t[17]; unsigned long long u; double d;
  strncpy(t,p,16); t[16]=0;
  u=strtoull(t,NULL,16); memcpy(&d,&u,8); return d;
}
static double rd_real(){
  char w[64];
  if(!next_tok(w)){ printf("  FATAL: parse EOF (real)\n"); exit(2); }
  return hex16(w);
}
/* v3 dump: ONE 32-hex token per complex (re bits then im bits; the C7 dump
   used two 16-hex tokens) */
static double2 rd_cplx(){
  char w[80]; double2 z;
  if(!next_tok(w)){ printf("  FATAL: parse EOF (cplx)\n"); exit(2); }
  z.x=hex16(w); z.y=hex16(w+16);
  return z;
}
static int try_secr(const char *name,double *dst,long long n){
  char w[64]; size_t sv=PC; long long q;
  if(!next_tok(w)||strcmp(w,"BEGIN")!=0){ PC=sv; return 0; }
  if(!next_tok(w)||strcmp(w,name)!=0){ PC=sv; return 0; }
  for(q=0;q<n;q++) dst[q]=rd_real();
  expect_tok("END"); expect_tok(name);
  return 1;
}
static int try_secc(const char *name,double2 *dst,long long n){
  char w[64]; size_t sv=PC; long long q;
  if(!next_tok(w)||strcmp(w,"BEGIN")!=0){ PC=sv; return 0; }
  if(!next_tok(w)||strcmp(w,name)!=0){ PC=sv; return 0; }
  for(q=0;q<n;q++) dst[q]=rd_cplx();
  expect_tok("END"); expect_tok(name);
  return 1;
}
static void expect_secr(const char *name,double *dst,long long n){
  if(!try_secr(name,dst,n)){
    printf("  FATAL: dump missing BEGIN %s\n",name); exit(2); }
}
static void expect_secc(const char *name,double2 *dst,long long n){
  if(!try_secc(name,dst,n)){
    printf("  FATAL: dump missing BEGIN %s\n",name); exit(2); }
}
static int try_path(char *dst){
  char w[64]; size_t sv=PC;
  if(!next_tok(w)||strcmp(w,"BEGIN")!=0){ PC=sv; return 0; }
  if(!next_tok(w)||strcmp(w,"PQPATH")!=0){ PC=sv; return 0; }
  if(!next_tok(w)){ PC=sv; return 0; }
  strncpy(dst,w,63); dst[63]=0;
  expect_tok("END"); expect_tok("PQPATH");
  return 1;
}
/* K=/K2= tokens carry cx(K): 32 hex chars (re bits then im bits); the real
   part is the FIRST 16 hex chars (strtoull on all 32 would ERANGE-saturate) */
static double khex(const char *w){
  const char *p=strchr(w,'=');
  if(p==NULL) p=w-1;
  return hex16(p+1);
}

typedef struct {
  int g_,m_,ix,iz,cf_; double K,K2;
  double2 IN[8*NY];
  double2 CTg[NY],UTg[NY],VTg[NY],HTg[NY],HYg[NY],PHIg[NY],FXg[NY],FYg[NY],
          NCg[NY],RCg[NY],R1g[NY],THg[NY],R2g[NY],CN1g[NY],Bg[NY],
          PNg[NY],BUg[NY],BVg[NY],UNg[NY],VNg[NY];
  double2 RHS2g[2*NY],PQY2g[2*NY];
  double LUTHg[5*NY],LUCHg[5*NY],LUVg[5*NY],MINPIVg[4];
  char PQPATH[64];
  unsigned int have; int hasLU,hasMPIV,hasPATH;
} PU_t;
typedef struct { int ui,cf_; double k; double2 IN[8*NY],OUT[8*NY]; } CU_t;
typedef struct { int g_,m_,cf_; double K,K2;
                 double2 INQ[8*NY],OUTQ[8*NY]; } FU_t;
static PU_t pu[24]; static int npu=0;
static CU_t cu[4]; static int ncu=0;
static FU_t fu[8]; static int nfu=0;
static double Yh[NY],LH1Uh[3*NY],RH1Uh[5*NY],LH2Uh[3*NY],RH2Uh[5*NY],
              LH1Ph[3*NY],RH1Ph[5*NY],FDh[10];
static double BFg[2][8][NY];
static double COMMCg[2][NY];      /* v3 dump: BF_COMM_C is REAL (run_cd
                                     base_fields returns a real coefficient);
                                     the C7 dump carried complex(c,0) */
static double2 COMMCz[2][NY];     /* device feed: complex(c, +0.0) */
static double MUWg[2][2];

static void parse_dump(FILE *fp){
  char w[64]; int g,ui,p;
  size_t cap=1u<<20, len=0, got;
  PB=(char*)malloc(cap);
  for(;;){
    if(len+65536>cap){ cap*=2; PB=(char*)realloc(PB,cap); }
    got=fread(PB+len,1,65536,fp); len+=got;
    if(got==0) break;
  }
  PL=len; PC=0;
  while(PC<PL&&PB[PC]!='\n') PC++;
  if(PC<PL) PC++;
  expect_tok("BEGIN"); expect_tok("GLOBAL");             // BEGIN GLOBAL
  expect_secr("Y",Yh,NY);                                // Y
  expect_secr("LH2U",LH2Uh,3*NY);                        // LH2U
  expect_secr("RH2U",RH2Uh,5*NY);                        // RH2U
  expect_secr("LH1U",LH1Uh,3*NY);                        // LH1U
  expect_secr("RH1U",RH1Uh,5*NY);                        // RH1U
  expect_secr("LH1P",LH1Ph,3*NY);                        // LH1P
  expect_secr("RH1P",RH1Ph,5*NY);                        // RH1P
  expect_secr("FD",FDh,10);                              // FD
  expect_tok("END"); expect_tok("GLOBAL");               // END GLOBAL
  for(g=0;g<2;g++){
    int gg;
    expect_tok("CFG");                                   // cfg header line
    next_tok(w); gg=atoi(w+1);
    if(gg!=g){ printf("  FATAL: CFG g%d != g%d\n",gg,g); exit(2); }
    next_tok(w);
    next_tok(w);
    expect_secr("BF_RHO",BFg[g][0],NY);                  // BF_RHO
    expect_secr("BF_RHOINV",BFg[g][1],NY);               // BF_RHOINV
    expect_secr("BF_C0",BFg[g][2],NY);                   // BF_C0
    expect_secr("BF_FP2",BFg[g][3],NY);                  // BF_FP2
    expect_secr("BF_MU0H",BFg[g][4],NY);                 // BF_MU0H
    expect_secr("BF_DC0",BFg[g][5],NY);                  // BF_DC0
    expect_secr("BF_COMM_C",COMMCg[g],NY);               // BF_COMM_C
    expect_secr("BF_CH_C",BFg[g][6],NY);                 // BF_CH_C
    expect_secr("BF_MU_T",BFg[g][7],NY);                 // BF_MU_T
    expect_tok("MUW");
    MUWg[g][0]=rd_real(); MUWg[g][1]=rd_real();
  }
  p=0;
  while(peek_tok(w)&&strcmp(w,"UNIT")==0){
    next_tok(w);                                         // unit header
    next_tok(w); if(sscanf(w,"g%d_m%d",&pu[p].g_,&pu[p].m_)!=2){
      printf("  FATAL: bad unit id '%s'\n",w); exit(2); }
    next_tok(w); pu[p].cf_=(strncmp(w,"cfg=bulk",8)==0)?0:1;
    next_tok(w); pu[p].ix=atoi(w+3);
    next_tok(w); pu[p].iz=atoi(w+3);
    next_tok(w); pu[p].K=khex(w);
    next_tok(w); pu[p].K2=khex(w);
    next_tok(w); next_tok(w);                            // kxkz line
    expect_secc("IN_C",pu[p].IN+0*NY,NY);                // IN_C
    expect_secc("IN_U",pu[p].IN+1*NY,NY);                // IN_U
    expect_secc("IN_V",pu[p].IN+2*NY,NY);                // IN_V
    expect_secc("IN_P",pu[p].IN+3*NY,NY);                // IN_P
    expect_secc("IN_CM",pu[p].IN+4*NY,NY);               // IN_CM
    expect_secc("IN_UM",pu[p].IN+5*NY,NY);               // IN_UM
    expect_secc("IN_VM",pu[p].IN+6*NY,NY);               // IN_VM
    expect_secc("IN_PM",pu[p].IN+7*NY,NY);               // IN_PM
    pu[p].have=0;
    if(try_secc("CT",pu[p].CTg,NY)) pu[p].have|=1u<<0;    // CT
    if(try_secc("UT",pu[p].UTg,NY)) pu[p].have|=1u<<1;    // UT
    if(try_secc("VT",pu[p].VTg,NY)) pu[p].have|=1u<<2;    // VT
    if(try_secc("HT",pu[p].HTg,NY)) pu[p].have|=1u<<3;    // HT
    if(try_secc("HY",pu[p].HYg,NY)) pu[p].have|=1u<<4;    // HY
    if(try_secc("PHI",pu[p].PHIg,NY)) pu[p].have|=1u<<5;  // PHI
    if(try_secc("FX",pu[p].FXg,NY)) pu[p].have|=1u<<6;    // FX
    if(try_secc("FY",pu[p].FYg,NY)) pu[p].have|=1u<<7;    // FY
    if(try_secc("NC",pu[p].NCg,NY)) pu[p].have|=1u<<8;    // NC
    if(try_secc("RC",pu[p].RCg,NY)) pu[p].have|=1u<<9;    // RC
    if(try_secc("R1",pu[p].R1g,NY)) pu[p].have|=1u<<10;   // R1
    if(try_secc("TH",pu[p].THg,NY)) pu[p].have|=1u<<11;   // TH
    if(try_secc("R2",pu[p].R2g,NY)) pu[p].have|=1u<<12;   // R2
    if(try_secc("CN1",pu[p].CN1g,NY)) pu[p].have|=1u<<13; // CN1
    if(try_secc("B",pu[p].Bg,NY)) pu[p].have|=1u<<14;     // B
    if(try_secc("RHS2",pu[p].RHS2g,2*NY)) pu[p].have|=1u<<15;  // RHS2
    if(try_secc("PQY2",pu[p].PQY2g,2*NY)) pu[p].have|=1u<<16;  // PQY2
    if(try_secc("PN",pu[p].PNg,NY)) pu[p].have|=1u<<17;   // PN
    if(try_secc("BU",pu[p].BUg,NY)) pu[p].have|=1u<<18;   // BU
    if(try_secc("BV",pu[p].BVg,NY)) pu[p].have|=1u<<19;   // BV
    if(try_secc("UN",pu[p].UNg,NY)) pu[p].have|=1u<<20;   // UN
    if(try_secc("VN",pu[p].VNg,NY)) pu[p].have|=1u<<21;   // VN
    pu[p].hasLU=try_secr("LUTH",pu[p].LUTHg,5*NY);        // LUTH
    pu[p].hasLU&=try_secr("LUCH",pu[p].LUCHg,5*NY);       // LUCH
    pu[p].hasLU&=try_secr("LUV",pu[p].LUVg,5*NY);         // LUV
    pu[p].hasMPIV=try_secr("MINPIV",pu[p].MINPIVg,4);     // MINPIV
    pu[p].hasPATH=try_path(pu[p].PQPATH);                 // PQPATH
    p++;
    if(p>24){ printf("  FATAL: >24 probe units\n"); exit(2); }
  }
  npu=p;
  { int g2,i2;
    for(g2=0;g2<2;g2++) for(i2=0;i2<NY;i2++){
      COMMCz[g2][i2].x=COMMCg[g2][i2]; COMMCz[g2][i2].y=0.0; }
  }
  expect_tok("BEGIN"); expect_tok("CTRLUNITS");          // CTRLUNITS
  for(ui=0;ui<4;ui++){
    expect_tok("CTRLUNIT");                              // ctrl header
    next_tok(w); cu[ui].ui=atoi(w);
    next_tok(w); cu[ui].cf_=(strncmp(w,"cfg=bulk",8)==0)?0:1;
    next_tok(w); cu[ui].k=strtod(w+2,NULL);
    /* per-channel interleaved IN/OUT pairs, exactly the dump emission order
       (first-occurrence normalization in parse_order_check cannot see this) */
    expect_secc("IN_C",cu[ui].IN+0*NY,NY);               // IN_C
    expect_secc("OUT_C",cu[ui].OUT+0*NY,NY);             // OUT_C
    expect_secc("IN_U",cu[ui].IN+1*NY,NY);               // IN_U
    expect_secc("OUT_U",cu[ui].OUT+1*NY,NY);             // OUT_U
    expect_secc("IN_V",cu[ui].IN+2*NY,NY);               // IN_V
    expect_secc("OUT_V",cu[ui].OUT+2*NY,NY);             // OUT_V
    expect_secc("IN_P",cu[ui].IN+3*NY,NY);               // IN_P
    expect_secc("OUT_P",cu[ui].OUT+3*NY,NY);             // OUT_P
    expect_secc("IN_CM",cu[ui].IN+4*NY,NY);              // IN_CM
    expect_secc("OUT_CM",cu[ui].OUT+4*NY,NY);            // OUT_CM
    expect_secc("IN_UM",cu[ui].IN+5*NY,NY);              // IN_UM
    expect_secc("OUT_UM",cu[ui].OUT+5*NY,NY);            // OUT_UM
    expect_secc("IN_VM",cu[ui].IN+6*NY,NY);              // IN_VM
    expect_secc("OUT_VM",cu[ui].OUT+6*NY,NY);            // OUT_VM
    expect_secc("IN_PM",cu[ui].IN+7*NY,NY);              // IN_PM
    expect_secc("OUT_PM",cu[ui].OUT+7*NY,NY);            // OUT_PM
  }
  ncu=4;
  expect_tok("END"); expect_tok("CTRLUNITS");            // END CTRLUNITS
  while(peek_tok(w)&&strcmp(w,"FP32UNIT")==0){
    int qf=nfu;
    next_tok(w);                                         // fp32 header
    next_tok(w); fu[qf].g_=atoi(w+1);
    next_tok(w); fu[qf].m_=atoi(w+1);
    next_tok(w); fu[qf].cf_=(strncmp(w,"cfg=bulk",8)==0)?0:1;
    /* per-channel interleaved pairs, exactly the dump emission order */
    expect_secc("INQ_C",fu[qf].INQ+0*NY,NY);             // INQ_C
    expect_secc("OUTQ_C",fu[qf].OUTQ+0*NY,NY);           // OUTQ_C
    expect_secc("INQ_U",fu[qf].INQ+1*NY,NY);             // INQ_U
    expect_secc("OUTQ_U",fu[qf].OUTQ+1*NY,NY);           // OUTQ_U
    expect_secc("INQ_V",fu[qf].INQ+2*NY,NY);             // INQ_V
    expect_secc("OUTQ_V",fu[qf].OUTQ+2*NY,NY);           // OUTQ_V
    expect_secc("INQ_P",fu[qf].INQ+3*NY,NY);             // INQ_P
    expect_secc("OUTQ_P",fu[qf].OUTQ+3*NY,NY);           // OUTQ_P
    expect_secc("INQ_CM",fu[qf].INQ+4*NY,NY);            // INQ_CM
    expect_secc("OUTQ_CM",fu[qf].OUTQ+4*NY,NY);          // OUTQ_CM
    expect_secc("INQ_UM",fu[qf].INQ+5*NY,NY);            // INQ_UM
    expect_secc("OUTQ_UM",fu[qf].OUTQ+5*NY,NY);          // OUTQ_UM
    expect_secc("INQ_VM",fu[qf].INQ+6*NY,NY);            // INQ_VM
    expect_secc("OUTQ_VM",fu[qf].OUTQ+6*NY,NY);          // OUTQ_VM
    expect_secc("INQ_PM",fu[qf].INQ+7*NY,NY);            // INQ_PM
    expect_secc("OUTQ_PM",fu[qf].OUTQ+7*NY,NY);          // OUTQ_PM
    nfu++;
    if(nfu>8){ printf("  FATAL: >8 fp32 units\n"); exit(2); }
  }
}
// ==== HOSTPARSE-END ====

static int cnt_fail=0, cnt_pass=0;
static long long modes_pass=0, modes_fail=0;
static int cmpd(double a,double b){
  unsigned long long ua,ub; memcpy(&ua,&a,8); memcpy(&ub,&b,8); return ua==ub; }
static int cmp2(double2 a,double2 b){ return cmpd(a.x,b.x)&&cmpd(a.y,b.y); }
static void gate(const char *unit,const char *name,int ok){
  printf("  %-22s %-24s %s\n",unit,name,ok?"PASS":"FAIL");
  if(ok){ cnt_pass++; }else{ cnt_fail++; }
}
static int cmp2col(double2 *got,double2 *ref){
  int q;
  for(q=0;q<NY;q++){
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
  long long q;
  for(q=0;q<n;q++){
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
  long long q;
  for(q=0;q<n;q++){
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
  int i;
  for(i=0;i<NY;i++){ cudaMemcpy(dev+(size_t)i*NX*NZ,h+i,16,cudaMemcpyHostToDevice); } }
static void get_col(double2 *h,const double2 *dev){
  int i;
  for(i=0;i<NY;i++){ cudaMemcpy(h+i,dev+(size_t)i*NX*NZ,16,cudaMemcpyDeviceToHost); } }

/* host mode rule (pin conv 1; bit-compared vs the runner table, G-C8a) */
static void mode_rule(long long m,int *ixp,int *izp,double *kxp,double *kzp,
                      double *Kp,double *K2p){
  int ix=(int)(m/NZ); if(!(ix<NX/2)){ ix=ix-NX; }
  int iz=(int)(m%NZ);
  /* v2: PI2/LX/LZ renamed PI2L/LXL/LZL - head.h #defines PI2, LX, LZ as
     macros; the macro expansion collided with these locals */
  double PI2L=6.283185307179586, LXL=5.0, LZL=5.0;
  double kx=(PI2L/LXL)*(double)ix, kz=(PI2L/LZL)*(double)iz;
  *ixp=ix; *izp=iz; *kxp=kx; *kzp=kz; *Kp=kx; *K2p=kx*kx+kz*kz;
}

/* ---- device globals ---- */
double *y_d,*LH1U_d,*RH1U_d,*LH2U_d,*RH2U_d,*LH1P_d,*RH1P_d;
double *LU1f_d,*LU2in_d,*LU2f_d,*FD_d;
double *TH5_d,*CH5_d,*MV5_d;
double *rho_d[2],*rhoinv_d[2],*c0_d[2],*fp2_d[2],*mu0h_d[2],*dc0_d[2];
double *chc_d[2],*mut_d[2];
double2 *commc_d[2];
double2 *raw_d,*rawq_d;
double2 *ctS,*utS,*vtS,*htS,*hyS,*cS,*cmS;
double2 *d2ctS,*PhiS,*FxS,*FyS,*PhiyS;
double2 *ncS,*rcS,*r1S,*thS,*r2S,*cn1S,*tmp1;
double2 *d2pre,*d2k,*dhyS,*bS,*fqxS,*fqyS,*dfqyS,*b2S,*PnS,*dpS,*lPS;
double2 *wuS,*buS,*lfxS,*wvS,*bvS,*ldpS,*lfyS,*unS,*vnS;
double2 *rhs2_d,*y2_d,*dout_d,*htw_d,*tdbg_d;
double *LUdbg_d;
double2 *golden_d,*GHOST_H;
int *flag_d,*fmm_d;
unsigned long long *pmin_d;
double muw[2][2];
dim3 grid(1,1), blk(1,NY);

/* prepare device inputs for one mode/column set: generate, apply the K2==0
   constraint reduction (v:=0, vm:=0 BEFORE the combos and end state, exactly
   the mirror's make_step order; this also zeroes the end state's v channel),
   scatter, combine */
static void gen_inputs(int g,unsigned long long m,double K2){
  gen_k<<<3,1024>>>(raw_d,m,g);
  if(K2==0.0){
    cudaMemset(raw_d+(size_t)2*NY,0,(size_t)NY*16);
    cudaMemset(raw_d+(size_t)6*NY,0,(size_t)NY*16);
  }
  scat_ck<<<1,NY>>>(cS,cmS,raw_d);
  comb_k<<<1,NY>>>(ctS,utS,vtS,htS,hyS,raw_d);
  cudaDeviceSynchronize();
}

/* the certified chain, offset-launched per mode (C7 launch order verbatim;
   the factor sets are built per mode pre-step by the certified assemblers;
   cfg selects the uploaded base-field set) */
static void run_chain(int cfx,double K,double K2){
  double DT=DT_C, DT3=3.0*DT;
  assemth_k<<<1,1>>>(TH5_d,LH2U_d,RH2U_d,FD_d,K2,FTH0_C,F1TH_C);
  lu_factor5_k<<<1,1>>>(TH5_d);
  assemch_k<<<1,1>>>(CH5_d,LH2U_d,RH2U_d,FD_d,K2,FCH0_C);
  lu_factor5_k<<<1,1>>>(CH5_d);
  mv_assem5_k<<<1,1>>>(MV5_d,LH2U_d,RH2U_d,rho_d[cfx],mut_d[cfx],K2,G0DT_C);
  lu_factor5_k<<<1,1>>>(MV5_d);
  /* coupling generation (C7-certified order) */
  rhmv5_k<<<grid,blk>>>(tmp1,RH2U_d,ctS);
  solve5_k<<<1,1>>>(d2pre,LU2f_d,tmp1);
  ksub_k<<<grid,blk>>>(d2ctS,d2pre,ctS,K2);
  phi_k<<<grid,blk>>>(PhiS,ctS,d2ctS,mu0h_d[cfx],fp2_d[cfx],c0_d[cfx],CN2_C);
  fx_k<<<grid,blk>>>(FxS,PhiS,UP_C,K);
  rhmv5_k<<<grid,blk>>>(tmp1,RH1U_d,PhiS);
  solve3_k<<<1,1>>>(PhiyS,LU1f_d,tmp1);
  fy_k<<<grid,blk>>>(FyS,PhiyS,UP_C);
  /* CH chain (C6-certified launches) */
  nc_k<<<grid,blk>>>(ncS,c0_d[cfx],dc0_d[cfx],utS,vtS,K);
  rc_k<<<grid,blk>>>(rcS,cS,cmS,ctS,ncS,chc_d[cfx],DT3);
  lhmv3_k<<<grid,blk>>>(r1S,LH2U_d,rcS);
  wz_rows_k<<<grid,blk>>>(r1S);
  solve5_k<<<1,1>>>(thS,TH5_d,r1S);
  lhmv3_k<<<grid,blk>>>(r2S,LH2U_d,thS);
  wz_rows_k<<<grid,blk>>>(r2S);
  solve5_k<<<1,1>>>(cn1S,CH5_d,r2S);
  /* NS substep (C5-certified consumers fed NON-ZERO F) */
  rhmv5_k<<<grid,blk>>>(tmp1,RH2U_d,hyS);
  solve5_k<<<1,1>>>(d2pre,LU2f_d,tmp1);
  ksub_k<<<grid,blk>>>(d2k,d2pre,hyS,K2);
  rhmv5_k<<<grid,blk>>>(tmp1,RH1U_d,hyS);
  solve3_k<<<1,1>>>(dhyS,LU1f_d,tmp1);
  bsrc_k<<<grid,blk>>>(bS,htS,dhyS,d2k,commc_d[cfx],K,DT);
  fqscale_k<<<grid,blk>>>(fqxS,FxS,rhoinv_d[cfx]);
  fqscale_k<<<grid,blk>>>(fqyS,FyS,rhoinv_d[cfx]);
  rhmv5_k<<<grid,blk>>>(tmp1,RH1U_d,fqyS);
  solve3_k<<<1,1>>>(dfqyS,LU1f_d,tmp1);
  divfr_k<<<grid,blk>>>(bS,fqxS,dfqyS,K);
  /* wall rows: ht ends + device Fy ends, arms ACTIVE (upz=0) */
  {
    double2 htw[6],fy0v,fynv; int q;
    for(q=0;q<3;q++){
      cudaMemcpy(&htw[q],htS+(size_t)q*NX*NZ,16,cudaMemcpyDeviceToHost);
      cudaMemcpy(&htw[3+q],htS+(size_t)(NY-3+q)*NX*NZ,16,cudaMemcpyDeviceToHost);
    }
    cudaMemcpy(&fy0v,FyS,16,cudaMemcpyDeviceToHost);
    cudaMemcpy(&fynv,FyS+(size_t)(NY-1)*NX*NZ,16,cudaMemcpyDeviceToHost);
    cudaMemcpy(htw_d,htw,(size_t)6*16,cudaMemcpyHostToDevice);
    wall_rows_k<<<1,1>>>(y_d,htw_d,muw[cfx][0],muw[cfx][1],fy0v,fynv,K,0,
                         FD_d,dout_d,tdbg_d);
  }
  lhmv3_k<<<grid,blk>>>(b2S,LH1U_d,bS);
  cudaMemset(rhs2_d,0,(size_t)2*NY*16);
  pack_rhs2_k<<<1,1>>>(rhs2_d,b2S,dout_d,K2);
  if(K2!=0.0){
    PQ_solve_k<<<1,1>>>(LH1P_d,RH1P_d,rhoinv_d[cfx],FD_d,K2,rhs2_d,y2_d,
                        NULL,LUdbg_d);
    pnscatter_k<<<1,1>>>(PnS,y2_d);
  }else{
    /* diagnostic PQ launch ONLY for the G-C8e MINPIV/PQPATH gates and the
       G-C8g bookkeeping (the mirror records the pinned system's min pivot
       at (0,0) too); the MAP slaves Pn/y2 to zero below (the certified k=0
       reduction) */
    PQ_solve_k<<<1,1>>>(LH1P_d,RH1P_d,rhoinv_d[cfx],FD_d,K2,rhs2_d,y2_d,
                        NULL,LUdbg_d);
    cudaMemset(PnS,0,(size_t)NY*(size_t)NX*NZ*16);
    cudaMemset(y2_d,0,(size_t)2*NY*16);
  }
  rhmv5_k<<<grid,blk>>>(tmp1,RH1U_d,PnS);
  solve3_k<<<1,1>>>(dpS,LU1f_d,tmp1);
  lhmv3_k<<<grid,blk>>>(lPS,LH2U_d,PnS);
  scale_dt_k<<<grid,blk>>>(wuS,rho_d[cfx],htS,DT);
  lhmv3_k<<<grid,blk>>>(buS,LH2U_d,wuS);
  busub_k<<<grid,blk>>>(buS,lPS,K);
  lhmv3_k<<<grid,blk>>>(lfxS,LH2U_d,FxS);
  badd_wz_k<<<grid,blk>>>(buS,lfxS);
  scale_dt_k<<<grid,blk>>>(wvS,rho_d[cfx],hyS,DT);
  lhmv3_k<<<grid,blk>>>(bvS,LH2U_d,wvS);
  lhmv3_k<<<grid,blk>>>(ldpS,LH2U_d,dpS);
  bsub_k<<<grid,blk>>>(bvS,ldpS);
  lhmv3_k<<<grid,blk>>>(lfyS,LH2U_d,FyS);
  badd_wz_k<<<grid,blk>>>(bvS,lfyS);
  solve5_k<<<1,1>>>(unS,MV5_d,buS);
  if(K2!=0.0){
    solve5_k<<<1,1>>>(vnS,MV5_d,bvS);
  }else{
    cudaMemset(vnS,0,(size_t)NY*(size_t)NX*NZ*16);
  }
  cudaDeviceSynchronize();
}

/* end state to host, 8 channels [cn1,un,vn,Pn | c,u,v,P] */
static void mv_end_to_host(double2 *dst8){
  get_col(dst8+0*NY,cn1S);
  get_col(dst8+1*NY,unS);
  get_col(dst8+2*NY,vnS);
  get_col(dst8+3*NY,PnS);
  cudaMemcpy(dst8+4*NY,raw_d+0*NY,(size_t)4*NY*16,cudaMemcpyDeviceToHost);
}

int main(int argc,char **argv){
  char w[64];
  int S=NX*NZ;
  long long NMODE=(long long)NX*NZ;

  if(argc!=5 && !(argc==6&&strcmp(argv[5],"--parsecheck")==0)){
    printf("usage: %s c8_mode_table.bin c8_golden.bin <golden_sha256> "
           "<modetable_sha256> < c8_probe_dump.txt [--parsecheck]\n",argv[0]);
    return 2;
  }

  /* ---- STEP 0: sha256 selftest + frozen-scalar record ---- */
  {
    SHC sc; unsigned char dg[32]; char hx[65];
    sha_init(&sc);
    sha_update(&sc,(const unsigned char*)"abc",3);
    sha_final(&sc,dg);
    sha_hexstr(dg,hx);
    printf("test_c8_full START (pin_c8 v2 2ccdda89; runner v3 9a723155)\n");
    printf("  sha256 selftest(abc)=%s\n",hx);
    /* G-C8z = selftest AND frozen-scalar cross-check: the hex-initialized
       constants must be bit-equal to the run_cd formulas (Cn=0.025, D_IM=1.0,
       WE=20, DT=5e-5, G0=1.5); a wrong literal fails HERE, not downstream */
    {
      /* v2: local Cn renamed CnL - head.h #defines Cn as a macro */
      double CnL=0.025,WE=20.0,D_IM=1.0,DT=5e-5,G0=1.5;
      double PE=3.0/CnL;
      double SC=2.0*CnL*sqrt(PE/(D_IM*DT));
      double SCS=SC*sqrt(1.5);
      double GC=-SCS/(2.0*(CnL*CnL));
      int sok=cmpd(0.75*sqrt(2.0)/(CnL*WE),UP_C)
             &&cmpd(CnL*CnL,CN2_C)
             &&cmpd(-(D_IM/PE)*(SCS/2.0),FTH0_C)
             &&cmpd((D_IM/PE)*(CnL*CnL),F1TH_C)
             &&cmpd(GC,FCH0_C)
             &&cmpd(G0/DT,G0DT_C)
             &&cmpd(DT,DT_C);
      gate("STEP0","G-C8z selftest+scalars",
           strcmp(hx,"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")==0
           &&sok);
    }
    printf("  frozen scalars: UP=%016llx CN2=%016llx FAC_TH0=%016llx "
           "F1_TH=%016llx FAC_CH0=%016llx G0DT=%016llx DT=%016llx\n",
           *(const unsigned long long*)&UP_C,*(const unsigned long long*)&CN2_C,
           *(const unsigned long long*)&FTH0_C,*(const unsigned long long*)&F1TH_C,
           *(const unsigned long long*)&FCH0_C,*(const unsigned long long*)&G0DT_C,
           *(const unsigned long long*)&DT_C);
  }

  /* ---- dump parse ---- */
  parse_dump(stdin);
  printf("  dump: %d probe units, 4 ctrl units, %d fp32 units\n",npu,nfu);
  if(npu!=24||ncu!=4||nfu!=8){
    printf("  FATAL: expected 24 probe + 4 ctrl + 8 fp32 units\n"); return 2;
  }
  { int q2; long long mf;
    for(q2=0;q2<nfu;q2++){
      double kx,kz; int ix,iz;
      mf=fu[q2].m_;
      mode_rule(mf,&ix,&iz,&kx,&kz,&fu[q2].K,&fu[q2].K2);
    }
  }

  /* --parsecheck: compile- and grammar-validation mode for the cluster round;
     runs the REAL compiled parser end-to-end, prints spot values, exits
     before any table/golden load or CUDA map work */
  if(argc==6){
    int p4;
    printf("PARSECHECK npu=%d ncu=%d nfu=%d\n",npu,ncu,nfu);
    printf("PARSECHECK Y[0]=%a Y[1]=%a FD[0]=%a FD[1]=%a\n",Yh[0],Yh[1],FDh[0],FDh[1]);
    printf("PARSECHECK MUW %a %a\n",MUWg[0][0],MUWg[1][0]);
    printf("PARSECHECK BF %a %a\n",BFg[0][0][0],BFg[1][4][0]);
    printf("PARSECHECK COMMC %a %a\n",COMMCg[0][0],COMMCg[1][0]);
    for(p4=0;p4<npu;p4++){
      int ix,iz; double kx,kz,K,K2;
      mode_rule((long long)pu[p4].m_,&ix,&iz,&kx,&kz,&K,&K2);
      if(ix!=pu[p4].ix||iz!=pu[p4].iz||!cmpd(K,pu[p4].K)||!cmpd(K2,pu[p4].K2)){
        printf("  PARSECHECK FAIL unit %d: id/K mismatch\n",p4);
        cnt_fail++;
      }
    }
    printf("PARSECHECK id/K/K2 mismatches=%d\n",cnt_fail);
    printf("PARSECHECK SUMMARY pass=%d fail=%d (exit 0 iff fail=0)\n",
           cnt_pass,cnt_fail);
    return cnt_fail;
  }

  /* ---- mode table transport + G-C8a ---- */
  {
    long long ntab; FILE *ft=fopen(argv[1],"rb");
    unsigned char *tab; long long m; int ok=1;
    if(!ft){ printf("  FATAL: cannot open %s\n",argv[1]); return 2; }
    fseek(ft,0,SEEK_END); ntab=ftell(ft); fseek(ft,0,SEEK_SET);
    if(ntab!=NMODE*6*8){
      printf("  FATAL: mode table %lld B != %lld B\n",ntab,NMODE*6*8);
      return 2;
    }
    tab=(unsigned char*)malloc((size_t)ntab);
    if(fread(tab,1,(size_t)ntab,ft)!=(size_t)ntab){
      printf("  FATAL: short table read\n"); return 2; }
    fclose(ft);
    {
      SHC sc; unsigned char dg[32]; char hx[65];
      sha_init(&sc); sha_update(&sc,tab,(size_t)ntab);
      sha_final(&sc,dg); sha_hexstr(dg,hx);
      if(strcmp(argv[4],REG_MODETABLE_SHA)!=0){
        printf("  FATAL: mode table sha argument %s != registered sha of"
               " record %s\n",argv[4],REG_MODETABLE_SHA);
        return 2;
      }
      if(strcmp(hx,REG_MODETABLE_SHA)!=0){
        printf("  FATAL: mode table sha mismatch: got %s expected %s\n",
               hx,REG_MODETABLE_SHA);
        return 2;
      }
      printf("  mode table sha OK (%lld B)\n",ntab);
    }
    for(m=0;m<NMODE&&ok;m++){
      int ix,iz; double kx,kz,K,K2;
      const double *tv=(const double*)(tab+(size_t)m*48);
      mode_rule(m,&ix,&iz,&kx,&kz,&K,&K2);
      if(!cmpd(tv[0],(double)ix)||!cmpd(tv[1],(double)iz)||!cmpd(tv[2],kx)
         ||!cmpd(tv[3],kz)||!cmpd(tv[4],K)||!cmpd(tv[5],K2)){
        printf("    G-C8a first mismatch mode %lld: table %.17g %.17g %.17g "
               "%.17g %.17g %.17g / rule %d %d %.17g %.17g %.17g %.17g\n",m,
               tv[0],tv[1],tv[2],tv[3],tv[4],tv[5],ix,iz,kx,kz,K,K2);
        ok=0;
      }
    }
    gate("GLOBAL","G-C8a mode table",ok);
    free(tab);
  }

  /* ---- golden transport (assert sha, upload, keep host copy) ---- */
  {
    long long ngold; FILE *fg=fopen(argv[2],"rb");
    unsigned char *gb;
    if(!fg){ printf("  FATAL: cannot open %s\n",argv[2]); return 2; }
    fseek(fg,0,SEEK_END); ngold=ftell(fg); fseek(fg,0,SEEK_SET);
    if(ngold!=2*NMODE*8*NY*16){
      printf("  FATAL: golden %lld B != %lld B\n",ngold,2*NMODE*8*NY*16);
      return 2;
    }
    gb=(unsigned char*)malloc((size_t)ngold);
    if(fread(gb,1,(size_t)ngold,fg)!=(size_t)ngold){
      printf("  FATAL: short golden read\n"); return 2; }
    fclose(fg);
    {
      SHC sc; unsigned char dg[32]; char hx[65];
      sha_init(&sc); sha_update(&sc,gb,(size_t)ngold);
      sha_final(&sc,dg); sha_hexstr(dg,hx);
      if(strcmp(argv[3],REG_GOLDEN_SHA)!=0){
        printf("  FATAL: golden sha argument %s != registered sha of record"
               " %s\n",argv[3],REG_GOLDEN_SHA);
        return 2;
      }
      if(strcmp(hx,REG_GOLDEN_SHA)!=0){
        printf("  FATAL: golden sha mismatch: got %s expected %s\n",
               hx,REG_GOLDEN_SHA);
        return 2;
      }
      printf("  golden sha OK (%lld B)\n",ngold);
    }
    cudaMalloc(&golden_d,(size_t)ngold);
    cudaMemcpy(golden_d,gb,(size_t)ngold,cudaMemcpyHostToDevice);
    GHOST_H=(double2*)gb;
  }

  /* ---- device setup ---- */
  cudaMalloc(&y_d,(size_t)NY*8);
  cudaMalloc(&LH1U_d,(size_t)3*NY*8); cudaMalloc(&RH1U_d,(size_t)5*NY*8);
  cudaMalloc(&LH2U_d,(size_t)3*NY*8); cudaMalloc(&RH2U_d,(size_t)5*NY*8);
  cudaMalloc(&LH1P_d,(size_t)3*NY*8); cudaMalloc(&RH1P_d,(size_t)5*NY*8);
  cudaMalloc(&LU1f_d,(size_t)3*NY*8);
  cudaMalloc(&LU2in_d,(size_t)5*NY*8); cudaMalloc(&LU2f_d,(size_t)5*NY*8);
  cudaMalloc(&TH5_d,(size_t)5*NY*8); cudaMalloc(&CH5_d,(size_t)5*NY*8);
  cudaMalloc(&MV5_d,(size_t)5*NY*8);
  cudaMalloc(&FD_d,(size_t)10*8);
  cudaMemcpy(y_d,Yh,(size_t)NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(LH1U_d,LH1Uh,(size_t)3*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(RH1U_d,RH1Uh,(size_t)5*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(LH2U_d,LH2Uh,(size_t)3*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(RH2U_d,RH2Uh,(size_t)5*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(LH1P_d,LH1Ph,(size_t)3*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(RH1P_d,RH1Ph,(size_t)5*NY*8,cudaMemcpyHostToDevice);
  cudaMemcpy(FD_d,FDh,(size_t)10*8,cudaMemcpyHostToDevice);
  {
    int cf;
    for(cf=0;cf<2;cf++){
      cudaMalloc(&rho_d[cf],(size_t)NY*8); cudaMalloc(&rhoinv_d[cf],(size_t)NY*8);
      cudaMalloc(&c0_d[cf],(size_t)NY*8); cudaMalloc(&fp2_d[cf],(size_t)NY*8);
      cudaMalloc(&mu0h_d[cf],(size_t)NY*8); cudaMalloc(&dc0_d[cf],(size_t)NY*8);
      cudaMalloc(&chc_d[cf],(size_t)NY*8); cudaMalloc(&mut_d[cf],(size_t)NY*8);
      cudaMalloc(&commc_d[cf],(size_t)NY*16);
      cudaMemcpy(rho_d[cf],BFg[cf][0],(size_t)NY*8,cudaMemcpyHostToDevice);
      cudaMemcpy(rhoinv_d[cf],BFg[cf][1],(size_t)NY*8,cudaMemcpyHostToDevice);
      cudaMemcpy(c0_d[cf],BFg[cf][2],(size_t)NY*8,cudaMemcpyHostToDevice);
      cudaMemcpy(fp2_d[cf],BFg[cf][3],(size_t)NY*8,cudaMemcpyHostToDevice);
      cudaMemcpy(mu0h_d[cf],BFg[cf][4],(size_t)NY*8,cudaMemcpyHostToDevice);
      cudaMemcpy(dc0_d[cf],BFg[cf][5],(size_t)NY*8,cudaMemcpyHostToDevice);
      cudaMemcpy(chc_d[cf],BFg[cf][6],(size_t)NY*8,cudaMemcpyHostToDevice);
      cudaMemcpy(mut_d[cf],BFg[cf][7],(size_t)NY*8,cudaMemcpyHostToDevice);
      cudaMemcpy(commc_d[cf],COMMCg[cf],(size_t)NY*16,cudaMemcpyHostToDevice);
      muw[cf][0]=MUWg[cf][0]; muw[cf][1]=MUWg[cf][1];
    }
  }
  cudaMemcpy(LU1f_d,LH1Uh,(size_t)3*NY*8,cudaMemcpyHostToDevice);
  lu_factor3_k<<<1,1>>>(LU1f_d);
  {
    double *LH2h5=(double*)malloc((size_t)5*NY*8); int i;
    for(i=0;i<NY;i++){
      LH2h5[i*5+0]=0.0; LH2h5[i*5+4]=0.0;
      LH2h5[i*5+1]=LH2Uh[i*3+0]; LH2h5[i*5+2]=LH2Uh[i*3+1];
      LH2h5[i*5+3]=LH2Uh[i*3+2];
    }
    cudaMemcpy(LU2in_d,LH2h5,(size_t)5*NY*8,cudaMemcpyHostToDevice);
    lu_factor5_k<<<1,1>>>(LU2in_d);
    cudaMemcpy(LU2f_d,LU2in_d,(size_t)5*NY*8,cudaMemcpyDeviceToDevice);
    free(LH2h5);
  }
  cudaMalloc(&raw_d,(size_t)8*NY*16); cudaMalloc(&rawq_d,(size_t)8*NY*16);
  cudaMalloc(&ctS,(size_t)NY*S*16); cudaMalloc(&utS,(size_t)NY*S*16);
  cudaMalloc(&vtS,(size_t)NY*S*16); cudaMalloc(&cS,(size_t)NY*S*16);
  cudaMalloc(&cmS,(size_t)NY*S*16); cudaMalloc(&htS,(size_t)NY*S*16);
  cudaMalloc(&hyS,(size_t)NY*S*16);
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
  cudaMalloc(&rhs2_d,(size_t)2*NY*16); cudaMalloc(&y2_d,(size_t)2*NY*16);
  cudaMalloc(&dout_d,(size_t)2*16); cudaMalloc(&htw_d,(size_t)6*16);
  cudaMalloc(&tdbg_d,(size_t)16);
  cudaMalloc(&LUdbg_d,(size_t)2*NY*13*8);
  cudaMalloc(&flag_d,4); cudaMalloc(&fmm_d,4);
  cudaMalloc(&pmin_d,4*8);
  {
    unsigned long long infb=0x7ff0000000000000ull;
    cudaMemcpy(pmin_d,&infb,8,cudaMemcpyHostToDevice);
    cudaMemcpy(pmin_d+1,&infb,8,cudaMemcpyHostToDevice);
    cudaMemcpy(pmin_d+2,&infb,8,cudaMemcpyHostToDevice);
    cudaMemcpy(pmin_d+3,&infb,8,cudaMemcpyHostToDevice);
  }
  cudaMemset(htw_d,0,(size_t)6*16);
  cudaDeviceSynchronize();

  /* ---- G-C8b: input generation (24 probes + 4 ctrl sentinels) ---- */
  {
    static double2 inb[8*NY];
    int p2,ui,ok=1;
    for(p2=0;p2<npu;p2++){
      gen_k<<<3,1024>>>(raw_d,(unsigned long long)pu[p2].m_,pu[p2].g_);
      cudaMemcpy(inb,raw_d,(size_t)8*NY*16,cudaMemcpyDeviceToHost);
      if(!cmp2vec(inb,pu[p2].IN,8*NY)){ ok=0; }
    }
    for(ui=0;ui<4;ui++){
      gen_k<<<3,1024>>>(raw_d,(unsigned long long)(NX*NZ+ui),0);
      cudaMemcpy(inb,raw_d,(size_t)8*NY*16,cudaMemcpyDeviceToHost);
      if(!cmp2vec(inb,cu[ui].IN,8*NY)){ ok=0; }
    }
    gate("GLOBAL","G-C8b INGEN bits",ok);
  }

  /* ---- G-C8c: positive-control family (offset-launch path) ---- */
  {
    static double2 end8[8*NY];
    int uic;
    for(uic=0;uic<4;uic++){
      char ulab[32];
      int cf=cu[uic].cf_;
      double K=cu[uic].k, K2=cu[uic].k*cu[uic].k;
      sprintf(ulab,"CTRL%d-%s-k%g",uic,cf==0?"bulk":"attached",cu[uic].k);
      gen_inputs(0,(unsigned long long)(NX*NZ+uic),K2);
      run_chain(cf,K,K2);
      mv_end_to_host(end8);
      gate(ulab,"G-C8c POSCTRL",cmp2vec(end8,cu[uic].OUT,8*NY));
    }
  }

  /* ---- G-C8e + G-C8f: probe rounds ---- */
  {
    static double2 hCT[NY],hUT[NY],hVT[NY],hHT[NY],hHY[NY],hT[NY],hV[2*NY];
    static double TH5h[5*NY],CH5h[5*NY],MV5h[5*NY],LUdbh[2*NY*13],mpi[4];
    int p3,q;
    for(p3=0;p3<npu;p3++){
      char ulab[32];
      int cf=pu[p3].cf_;
      int full=(pu[p3].have&1u)!=0;
      sprintf(ulab,"g%d_m%d",pu[p3].g_,pu[p3].m_);
      gen_inputs(pu[p3].g_,(unsigned long long)pu[p3].m_,pu[p3].K2);
      run_chain(cf,pu[p3].K,pu[p3].K2);
      if(full){
        get_col(hCT,ctS); gate(ulab,"G-C8e CT bits",cmp2col(hCT,pu[p3].CTg));
        get_col(hUT,utS); gate(ulab,"G-C8e UT bits",cmp2col(hUT,pu[p3].UTg));
        get_col(hVT,vtS); gate(ulab,"G-C8e VT bits",cmp2col(hVT,pu[p3].VTg));
        get_col(hHT,htS); gate(ulab,"G-C8e HT bits",cmp2col(hHT,pu[p3].HTg));
        get_col(hHY,hyS); gate(ulab,"G-C8e HY bits",cmp2col(hHY,pu[p3].HYg));
        get_col(hT,PhiS); gate(ulab,"G-C8e PHI bits",cmp2col(hT,pu[p3].PHIg));
        get_col(hT,FxS);  gate(ulab,"G-C8e FX bits",cmp2col(hT,pu[p3].FXg));
        get_col(hT,FyS);  gate(ulab,"G-C8e FY bits",cmp2col(hT,pu[p3].FYg));
        get_col(hT,ncS);  gate(ulab,"G-C8e NC bits",cmp2col(hT,pu[p3].NCg));
        get_col(hT,rcS);  gate(ulab,"G-C8e RC bits",cmp2col(hT,pu[p3].RCg));
        get_col(hT,r1S);  gate(ulab,"G-C8e R1 bits",cmp2col(hT,pu[p3].R1g));
        get_col(hT,thS);  gate(ulab,"G-C8e TH bits",cmp2col(hT,pu[p3].THg));
        get_col(hT,r2S);  gate(ulab,"G-C8e R2 bits",cmp2col(hT,pu[p3].R2g));
        get_col(hT,bS);   gate(ulab,"G-C8e B bits",cmp2col(hT,pu[p3].Bg));
        cudaMemcpy(hV,rhs2_d,(size_t)2*NY*16,cudaMemcpyDeviceToHost);
        gate(ulab,"G-C8e RHS2 bits",cmp2vec(hV,pu[p3].RHS2g,2*NY));
        cudaMemcpy(hV,y2_d,(size_t)2*NY*16,cudaMemcpyDeviceToHost);
        gate(ulab,"G-C8e PQY2 bits",cmp2vec(hV,pu[p3].PQY2g,2*NY));
        get_col(hT,buS);  gate(ulab,"G-C8e BU bits",cmp2col(hT,pu[p3].BUg));
        get_col(hT,bvS);  gate(ulab,"G-C8e BV bits",cmp2col(hT,pu[p3].BVg));
      }
      get_col(hT,cn1S); gate(ulab,"G-C8e CN1 bits",cmp2col(hT,pu[p3].CN1g));
      get_col(hT,unS);  gate(ulab,"G-C8e UN bits",cmp2col(hT,pu[p3].UNg));
      get_col(hT,vnS);  gate(ulab,"G-C8e VN bits",cmp2col(hT,pu[p3].VNg));
      get_col(hT,PnS);  gate(ulab,"G-C8e PN bits",cmp2col(hT,pu[p3].PNg));
      if(full){
        double mth=1e300,mch=1e300,muv=1e300,mpq=1e300;
        cudaMemcpy(TH5h,TH5_d,(size_t)5*NY*8,cudaMemcpyDeviceToHost);
        cudaMemcpy(CH5h,CH5_d,(size_t)5*NY*8,cudaMemcpyDeviceToHost);
        cudaMemcpy(MV5h,MV5_d,(size_t)5*NY*8,cudaMemcpyDeviceToHost);
        gate(ulab,"G-C8e LUTH bits",cmpdvec(TH5h,pu[p3].LUTHg,5*NY));
        gate(ulab,"G-C8e LUCH bits",cmpdvec(CH5h,pu[p3].LUCHg,5*NY));
        gate(ulab,"G-C8e LUV bits",cmpdvec(MV5h,pu[p3].LUVg,5*NY));
        for(q=0;q<NY;q++){
          double a=fabs(TH5h[q*5+2]); if(a<mth) mth=a;
          a=fabs(CH5h[q*5+2]); if(a<mch) mch=a;
          a=fabs(MV5h[q*5+2]); if(a<muv) muv=a;
        }
        cudaMemcpy(LUdbh,LUdbg_d,(size_t)2*NY*13*8,cudaMemcpyDeviceToHost);
        for(q=0;q<2*NY;q++){
          double a=fabs(LUdbh[q*13+6]); if(a<mpq) mpq=a;
        }
        mpi[0]=mth; mpi[1]=mch; mpi[2]=muv; mpi[3]=mpq;
        gate(ulab,"G-C8e MINPIV bits",cmpdvec(mpi,pu[p3].MINPIVg,4));
        gate(ulab,"G-C8e PQPATH",pu[p3].hasPATH
             &&strcmp(pu[p3].PQPATH,"banded-nopivot")==0);
      }
      if(pu[p3].ix==0){
        /* G-C8f: kx=0 class - FX VALUE exactly 0.0 at every row AND FX bits
           bit-equal to the mirror golden (the measured +/-0 definition) */
        int vall=1;
        get_col(hT,FxS);
        for(q=0;q<NY;q++){
          if(hT[q].x!=0.0||hT[q].y!=0.0){ vall=0; break; }
        }
        gate(ulab,"G-C8f KX0 FX audit",vall&&cmp2col(hT,pu[p3].FXg));
      }
    }
  }

  /* ---- G-C8h: fp32 arm report (measurement only, cannot fail) ---- */
  {
    static double2 end8[8*NY];
    int u2,ch,q;
    printf("G-C8h fp32 input-quantization arm (probe set, report only):\n");
    for(u2=0;u2<nfu;u2++){
      double devv[8];
      int inqmm=0;
      for(ch=0;ch<8;ch++) devv[ch]=0.0;
      gen_k<<<3,1024>>>(raw_d,(unsigned long long)fu[u2].m_,fu[u2].g_);
      quant_k<<<3,1024>>>(rawq_d,raw_d);
      cudaMemcpy(end8,rawq_d,(size_t)8*NY*16,cudaMemcpyDeviceToHost);
      for(q=0;q<8*NY;q++){
        if(!cmp2(end8[q],fu[u2].INQ[q])) inqmm++;
      }
      if(fu[u2].K2==0.0){
        /* the mirror quantizes the RAW x, then applies the K2==0 reduction
           inside the step; mirror order preserved here */
        cudaMemset(rawq_d+(size_t)2*NY,0,(size_t)NY*16);
        cudaMemset(rawq_d+(size_t)6*NY,0,(size_t)NY*16);
      }
      scat_ck<<<1,NY>>>(cS,cmS,rawq_d);
      comb_k<<<1,NY>>>(ctS,utS,vtS,htS,hyS,rawq_d);
      cudaDeviceSynchronize();
      run_chain(fu[u2].cf_,fu[u2].K,fu[u2].K2);
      get_col(end8+0*NY,cn1S); get_col(end8+1*NY,unS);
      get_col(end8+2*NY,vnS);  get_col(end8+3*NY,PnS);
      cudaMemcpy(end8+4*NY,rawq_d+0*NY,(size_t)4*NY*16,cudaMemcpyDeviceToHost);
      for(ch=0;ch<8;ch++){
        for(q=0;q<NY;q++){
          double2 a=fu[u2].OUTQ[ch*NY+q], b=end8[ch*NY+q];
          double na=sqrt(a.x*a.x+a.y*a.y);
          double dx=b.x-a.x, dy=b.y-a.y;
          double nq=sqrt(dx*dx+dy*dy);
          if(na>0.0){ double dd=nq/na; if(dd>devv[ch]) devv[ch]=dd; }
        }
      }
      printf("  FP32 g%d m%d: INQ bit-mismatches=%d; max rel dev vs mirror:"
             " C=%.3e U=%.3e V=%.3e P=%.3e CM=%.3e UM=%.3e VM=%.3e PM=%.3e\n",
             fu[u2].g_,fu[u2].m_,inqmm,devv[0],devv[1],devv[2],devv[3],
             devv[4],devv[5],devv[6],devv[7]);
    }
  }

  /* ---- G-C8d: ALL modes, both configs ---- */
  {
    static double2 end8[8*NY];
    int g; long long m;
    for(g=0;g<2;g++){
      for(m=0;m<NMODE;m++){
        int ix,iz; double kx,kz,K,K2;
        int fl;
        mode_rule(m,&ix,&iz,&kx,&kz,&K,&K2);
        gen_inputs(g,(unsigned long long)m,K2);
        run_chain(g,K,K2);
        pivmin5_k<<<1,NY>>>(TH5_d,pmin_d+0);
        pivmin5_k<<<1,NY>>>(CH5_d,pmin_d+1);
        pivmin5_k<<<1,NY>>>(MV5_d,pmin_d+2);
        pivmin13_k<<<2,257>>>(LUdbg_d,pmin_d+3);
        cudaMemset(flag_d,0,4);
        { int big=0x7fffffff;
          cudaMemcpy(fmm_d,&big,4,cudaMemcpyHostToDevice); }
        cmp8_k<<<17,128>>>(cn1S,unS,vnS,PnS,raw_d,
            golden_d+((size_t)(g*NMODE+m))*8*NY,flag_d,fmm_d);
        cudaMemcpy(&fl,flag_d,4,cudaMemcpyDeviceToHost);
        if(fl==0){
          modes_pass++;
          if(m%4096==0){
            printf("G-C8d MODE g=%d m=%lld PASS (progress)\n",g,m);
          }
        }else{
          long long base,q;
          modes_fail++;
          mv_end_to_host(end8);
          base=((long long)g*NMODE+m)*8*NY;
          for(q=0;q<8*NY;q++){
            if(!cmp2(end8[q],GHOST_H[base+q])){
              unsigned long long a,b,c,d;
              memcpy(&a,&end8[q].x,8); memcpy(&b,&end8[q].y,8);
              memcpy(&c,&GHOST_H[base+q].x,8); memcpy(&d,&GHOST_H[base+q].y,8);
              printf("G-C8d MODE g=%d m=%lld FAIL first mismatch ch %d row %d:"
                     " got %016llx %016llx ref %016llx %016llx\n",
                     g,m,(int)(q/NY),(int)(q%NY),a,b,c,d);
              break;
            }
          }
          if(q==8*NY){
            printf("G-C8d MODE g=%d m=%lld FAIL (device flag, host re-walk "
                   "clean - investigate)\n",g,m);
          }
        }
      }
    }
  }

  /* ---- G-C8g: banded-nopivot conditioning, all modes ---- */
  {
    unsigned long long mb[4]; double mv[4]; int i,ok=1;
    cudaMemcpy(mb,pmin_d,4*8,cudaMemcpyDeviceToHost);
    for(i=0;i<4;i++){ memcpy(&mv[i],&mb[i],8); if(!(mv[i]>=1e-8)) ok=0; }
    printf("  all-mode min pivots: LUth=%.17g LUch=%.17g LUv=%.17g PQ=%.17g\n",
           mv[0],mv[1],mv[2],mv[3]);
    gate("GLOBAL","G-C8g MINPIV>=1e-8",ok);
  }

  printf("SUMMARY pass=%d fail=%d modes_pass=%lld modes_fail=%lld\n",
         cnt_pass,cnt_fail,modes_pass,modes_fail);
  return cnt_fail+(int)modes_fail;
}
