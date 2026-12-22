/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- C1: the (P,q) pressure-solve kernel of Scheme S.
//                     Per-wavenumber interleaved 2NY banded system, bandwidth
//                     (6,6), no-pivot banded Doolittle fused with forward
//                     substitution, back substitution. Gate: row-exact vs the
//                     frozen Python replica (cert pin_c1.md; canvas section 15).
// AUTHOR: ----------- Vibe (Marc Avila session, 2026-12-22)
// BASIS:  ----------- LU_pg_k pattern (mod_linear.cu) at band width 13;
//                     certified replica run_c4.py build_pq/band_factor/
//                     band_solve (bit-exact transcription, see below).
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// BIT-EXACTNESS CONTRACT (canvas 15.3/15.4):
//  - Assembly: every matrix entry comes from a SINGLE source term (no fp
//    accumulation); band slots beyond a row's support hold +0.0 and adding/
//    subtracting them is bit-preserving (0.0 + (-0.0) = +0.0 etc.), so the
//    slot loop reproduces the replica's dense-range loop exactly.
//  - Elimination follows band_factor's order verbatim: pivot = A[k][k];
//    for i = k+1..k+6: m = A[i][k]/piv; A[i][k] = m (stored even when 0);
//    if (m != 0.0) for j = k+1..k+12 (ascending): A[i][j] -= m*A[k][j].
//    The pivot row is read through the band with the structural zero beyond
//    d = 12 (fill-in provably never exceeds d = 11; canvas 15.3 note).
//  - Forward substitution is band_solve's pass reordered into the pivot loop
//    (contributions to b[i] arrive in ascending k = ascending j, same
//    multipliers, same b[k] = x[k] values): bit-identical.
//  - Back substitution is band_solve's pass verbatim (j ascending, division
//    last). Zero L multipliers are NOT skipped in the substitutions (the
//    s -= 0.0*b[j] op is sign-relevant in fp: (-0.0) - (-0.0) = +0.0).
//  - Complex rhs: the matrix is real, so the solve is two real solves; the
//    kernel's componentwise double2 path is bit-exact vs Python's complex
//    arithmetic (real x complex products and complex/real divisions are
//    componentwise-exact in CPython/IEEE).
//  - GATE BUILDS OF THIS FILE MUST COMPILE WITH -fmad=false (canvas 15.4):
//    the update A[i][j] -= m*A[k][j] is what nvcc contracts into an FMA.
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/

// Band offset of column j in row i: d = j - i + 6 (valid 0..12). Assembly
// slots whose interleaved column falls outside the row's window are skipped:
// those dense cells are never written by get_CD_dev2 (support-exact ranges)
// and hold +0.0, so the skipped contributions are bit-preserving.
#define PQ_ML 6
#define PQ_MU 6
#define PQ_NB 13
#define PQ_N2 (2*NY)

// j0 mapping transcribed verbatim from init_cfd's band compression
// (mod_compFD.cu): j0LH = l_LH-(i-1)+r_LH-(i+1)+i-1, same pattern for RH.
__device__ inline int pq_j0LH(int i){
  int l = max(i-1,0), r = min(i+1,NY-1);
  return l-(i-1)+r-(i+1)+i-1;
}
__device__ inline int pq_j0RH(int i){
  int l = max(i-2,0), r = min(i+2,NY-1);
  return l-(i-2)+r-(i+2)+i-2;
}

// THE C1 KERNEL. One thread per wavenumber; k2 is the squared perpendicular
// wavenumber of the thread's mode (C1 certifies semantics at a fixed k2; the
// production per-k launch mapping is C4 integration scope, canvas 15.1).
// LH_1: 3*NY band array, RH_1: 5*NY band array (init_cfd layouts),
// rhoinv: NY, FD: 10 (fd_wall_rows layout), rhs/x: PQ_N2 double2.
// AB_dbg: optional device dump of the ASSEMBLED bands (G-C1a), 13*N2 doubles,
//         written BEFORE elimination; pass NULL to skip.
extern "C" __global__ void PQ_solve_k(const double *LH_1,const double *RH_1,
    const double *rhoinv,const double *FD,double k2,
    const double2 *rhs,double2 *x,double *AB_dbg,double *LU_dbg){

  // Stopper (production pattern)
  int tid=blockIdx.x*blockDim.x+threadIdx.x;
  if(tid>=NX*NZ){return;}

  // Banded system, 13 entries per row (local memory, ~53 KB/thread)
  double AB[PQ_NB*PQ_N2];
  for(int r=0;r<PQ_N2;r++){
    for(int d=0;d<PQ_NB;d++){AB[r*PQ_NB+d]=0.0;}
  }

  // ASSEMBLE (canvas 15.2, replica build_pq verbatim) ----------------------
  // Column indices are INTERLEAVED: q-channel col = 2j, P-channel col = 2j+1,
  // where j is the y-index of the band slot (j0LH/j0RH mapping).
  // Even rows r=2i: M[r][2j]   += LH_1[i,j] (j0LH mapping, 3 slots)
  //                 M[r][2j+1] -= RH_1[i,j] (j0RH mapping, 5 slots)
  for(int i=0;i<NY;i++){
    int r=2*i;
    int j0=pq_j0LH(i);
    for(int a=0;a<3;a++){
      int j=j0+a; if(j<0||j>=NY){continue;}
      int d=2*j-r+PQ_ML; if(d<0||d>=PQ_NB){continue;}
      AB[r*PQ_NB+d]+=LH_1[i*3+a];
    }
    j0=pq_j0RH(i);
    for(int a=0;a<5;a++){
      int j=j0+a; if(j<0||j>=NY){continue;}
      int d=2*j+1-r+PQ_ML; if(d<0||d>=PQ_NB){continue;}
      AB[r*PQ_NB+d]-=RH_1[i*5+a];
    }
  }
  // Wall data rows (q-Dirichlet on the P-channel via the FD rows)
  for(int a=0;a<3;a++){
    int col=2*a+1;             int d=col-1+PQ_ML;
    AB[1*PQ_NB+d]+=FD[a];
    col=2*(NY-3+a)+1;          d=col-(PQ_N2-1)+PQ_ML;
    AB[(PQ_N2-1)*PQ_NB+d]+=FD[7+a];
  }
  // Odd interior rows r=2i+1: M[r][2j]   += RH_1[i,j]*rhoinv[j]
  //                           M[r][2j+1] -= k2*LH_1[i,j]*rhoinv[j]
  // (the k2 product is LEFT-ASSOCIATED (k2*LH1)*rhoinv, matching the replica)
  for(int i=1;i<NY-1;i++){
    int r=2*i+1;
    int j0=pq_j0RH(i);
    for(int a=0;a<5;a++){
      int j=j0+a; if(j<0||j>=NY){continue;}
      int d=2*j-r+PQ_ML; if(d<0||d>=PQ_NB){continue;}
      AB[r*PQ_NB+d]+=RH_1[i*5+a]*rhoinv[j];
    }
    j0=pq_j0LH(i);
    for(int a=0;a<3;a++){
      int j=j0+a; if(j<0||j>=NY){continue;}
      int d=2*j+1-r+PQ_ML; if(d<0||d>=PQ_NB){continue;}
      AB[r*PQ_NB+d]-=k2*LH_1[i*3+a]*rhoinv[j];
    }
  }
  // k=0 gauge pin: row 3 -> P_1 = 0 (rhs[3] = 0 handled by the caller;
  // Amendment-1: the pinned row's rhs must be 0, canvas 13.7)
  if(k2==0.0){
    for(int d=0;d<PQ_NB;d++){AB[3*PQ_NB+d]=0.0;}
    AB[3*PQ_NB+PQ_ML]=1.0;
  }
  // G-C1a dump (assembled bands, before elimination)
  if(AB_dbg!=NULL){
    for(int r=0;r<PQ_N2;r++){
      for(int d=0;d<PQ_NB;d++){AB_dbg[r*PQ_NB+d]=AB[r*PQ_NB+d];}
    }
  }

  // ELIMINATION + FORWARD SUBSTITUTION (fused, bit-exact; canvas 15.3) -----
  // x starts as the rhs; each pivot k folds x[k] (final by then) into the
  // rows below; contributions to x[i] arrive with ascending pivot index,
  // which is band_solve's ascending-j forward pass exactly.
  for(int i=0;i<PQ_N2;i++){x[i]=rhs[i];}
  for(int k=0;k<PQ_N2;k++){
    double piv=AB[k*PQ_NB+PQ_ML];
    int iend=min(PQ_N2,k+PQ_ML+1);
    for(int i=k+1;i<iend;i++){
      int dk=PQ_ML-(i-k);                 // offset of column k in row i
      double m=AB[i*PQ_NB+dk]/piv;
      AB[i*PQ_NB+dk]=m;                   // stored even when 0 (band_factor)
      if(m!=0.0){
        for(int j=k+1;j<min(PQ_N2,k+PQ_ML+PQ_MU+1);j++){
          int di=j-i+PQ_ML;
          if(di<0||di>=PQ_NB){continue;}  // beyond row i's band: +0.0 cell
          int dkj=j-k+PQ_ML;
          double akj=(dkj<PQ_NB)?AB[k*PQ_NB+dkj]:0.0;  // structural 0 beyond
          AB[i*PQ_NB+di]-=m*akj;
        }
      }
      // forward substitution contribution (b[i] -= m * x[k]); NOT gated on
      // m != 0.0? band_factor gates only the ROW update; band_solve's
      // forward pass subtracts A[i][k]*b[k] for ALL k (m == 0 stored):
      // subtract unconditionally (sign-exact; see contract above).
      x[i].x-=m*x[k].x; x[i].y-=m*x[k].y;
    }
  }
  // NOTE on the fused forward pass: x starts as the rhs and accumulates one
  // contribution per earlier pivot (m stored even when 0, subtract
  // unconditional); the loop order (pivot k ascending, rows i ascending)
  // reproduces band_solve's forward pass exactly.

  // G-C1b dump (LU bands after elimination, before back substitution)
  if(LU_dbg!=NULL){
    for(int r=0;r<PQ_N2;r++){
      for(int d=0;d<PQ_NB;d++){LU_dbg[r*PQ_NB+d]=AB[r*PQ_NB+d];}
    }
  }

  // BACK SUBSTITUTION (band_solve verbatim: j ascending, divide last) ------
  // band_solve walks j to i+12 on the DENSE rows (cells beyond the band hold
  // +0.0 and the s -= 0.0*x[j] ops are sign-relevant, so they are NOT
  // skipped); the band view reads them through the bounds-checked zero.
  for(int i=PQ_N2-1;i>=0;i--){
    double sr=x[i].x, si=x[i].y;
    int jend=min(PQ_N2,i+PQ_ML+PQ_MU+1);
    for(int j=i+1;j<jend;j++){
      int di=j-i+PQ_ML;
      double a=(di<PQ_NB)?AB[i*PQ_NB+di]:0.0;
      sr-=a*x[j].x; si-=a*x[j].y;
    }
    double piv=AB[i*PQ_NB+PQ_ML];
    x[i].x=sr/piv; x[i].y=si/piv;
  }
}
