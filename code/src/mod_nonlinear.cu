#include"head.h"
#if V2E_MODE==2
extern __device__ float g_v2e_s0;
#endif
#if V2E_RCLIP
// S6B C1 rho-saturation (soft clip): saturated (c+1) factor s_sat(c).
// delta_neg dn = 2*rho_r/(1-rho_r) = distance beyond c=1 where linear rho(c)=0.
//   |c|<=1 : s_sat = c+1                          (bitwise identical to BASE)
//   c> 1   : s_sat = 2+dn*(1-exp(-(c-1)/dn))  C1 at c=1; rho -> 0+ monotone, >0
//   c<-1   : s_sat = -dn*(1-exp( (c+1)/dn))  C1 at c=-1; rho -> 1+rho_r, >0
__device__ __forceinline__ float v2e_rclip_cp1(float c){
  const float dn=2.0f*float(rho_r)/(1.0f-float(rho_r));
  float s=c+1.0f;
  if(s> 2.0f){return 2.0f+dn*(1.0f-expf(-(s-2.0f)/dn));}
  if(s< 0.0f){return -dn*(1.0f-expf(s/dn));}
  return s;
}
#endif
/*+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- SUBROUTINES to calculate the nonlinear terms in NSeq
// AUTHOR: ----------- Daniel Morón Montesdeoca
// DATE:   ----------- 11/04/2022
/*+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// GUIDE
// d1ux -> du/dy;     d1uy -> du/dz;     d1uz -> dv/dx
// d2ux -> dv/dz;     d2uy -> dw/dx;     d2uz -> dw/dy
/*++++++++++++++++++++++++++++++ KERNELS ++++++++++++++++++++++++++++++++*/
// KERNEL TO CALC NONLINEAR.............................................../
static __global__ void calcNonlinear_k(float*uxK,float *uyK,float *uzK,
  float *d1ux,float *d1uy,float *d1uz,float *d2ux,float *d2uy,float *d2uz,
  float *d3ux,float *d3uy,float *d3uz,float *dcx,float *dcy,float *dcz,float *cK){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Stopper % index
  if(k>=2*NXP*NZP || i>=NY){return;}  int h=i*(2*NXP*NZP)+k;
  // Write velocity
  float ux=uxK[h], uy=uyK[h], uz=uzK[h], c=cK[h];
  // Write dudx
  float dxux=d3ux[h],  dxuy=d1uz[h], dxuz=d2uy[h];
  // Write dudy
  float dyux=d1ux[h],  dyuy=d3uy[h], dyuz=d2uz[h];
  // Write dudz
  float dzux=d1uy[h],  dzuy=d2ux[h], dzuz=d3uz[h];
  // Write dc
  float dcdx=dcx[h],   dcdy=dcy[h],  dcdz=dcz[h];
  // Write Hx, Hy, Hz, HT
  float Hx, Hy, Hz, Mx, My, Mz;
  // Rho factor
#if V2E_RCLIP
  float rh_fc=1.0+0.5*(rho_r-1.0)*v2e_rclip_cp1(c);
  // Buoyancy force! No gravity
  float buoy =-0.5*(rho_r-1.0)*v2e_rclip_cp1(c)/(float(Fr)*float(Fr));
#else
  float rh_fc=1.0+0.5*(rho_r-1.0)*(c+1);
  // Buoyancy force! No gravity
  float buoy =-0.5*(rho_r-1.0)*(c+1)/(float(Fr)*float(Fr));
#endif
  // Factor of the viscosity gradient: d(mu)/dc = 0.5*(mu_r-1)/Re
  // (the mu(c)-Laplacian(u) piece keeps its own factor in calcNL_NSE_Vc_k)
  float dmu_fc=0.5*(mu_r-1.0)/float(Re);
  // 1.Compute the Hx, Hy, Hz for the matched case
  //    Advective form -(u.grad)u (Dani, 2026-12) instead of the rotational
  //    u x omega: identical for matched density, where the difference
  //    -rho*grad(|u|^2/2) is a pure gradient absorbed by the pressure
  //    elimination; for variable density it restores the missing
  //    dynamic-pressure term -grad(rho) x grad(|u|^2/2) at the interface.
  Hx=-ux*dxux-uy*dyux-uz*dzux; 
  Hy=-ux*dxuy-uy*dyuy-uz*dzuy; 
  Hz=-ux*dxuz-uy*dyuz-uz*dzuz; 
  // 2.Compute the Hx, Hy, Hz for the variable density case
  Hx=rh_fc*Hx;      Hy=rh_fc*Hy+buoy;  Hz=rh_fc*Hz; 
  // 3. Compute the variable viscosity terms (donot multiply by dmu_fc)
  Mx=    dcdx*2*dxux   + dcdy*(dyux+dxuy) + dcdz*(dzux+dxuz); 
  My= dcdx*(dyux+dxuy) +   dcdy*2*dyuy    + dcdz*(dyuz+dzuy);
  Mz= dcdx*(dzux+dxuz) + dcdy*(dyuz+dzuy) +   dcdz*2*dzuz   ;
  // Save to dx.. structure
  d1ux[h]=Hx+dmu_fc*Mx; d1uy[h]=Hy+dmu_fc*My; d1uz[h]=Hz+dmu_fc*Mz;   return;
}// END KERNEL TO CALC NONLINEAR........................................../

// KERNEL TO CALC NONLINEAR TERM OF THE NSE WITH CH TERM................../
static __global__ void calcNL_NSE_CH_k(float *rhxK,float *rhyK,float *rhzK,
		float *cK,float *dvxK,float *dvyK,float *dvzK,float We){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Stopper % index 
  if(k>=2*NXP*NZP || i>=NY){return;}  int h=i*(2*NXP*NZP)+k;
  // Read
  float c=cK[h], dvx=dvxK[h], dvy=dvyK[h], dvz=dvzK[h];
  // Parameter of the forcing
  float Up=0.25*3.0*sqrtf(2.0)*(1.0/float(Cn*We)); 
  // Compute and save
  rhxK[h]+=-Up*c*dvx;   
  rhyK[h]+=-Up*c*dvy;   
  rhzK[h]+=-Up*c*dvz; return; 
}// END KERNEL TO CALC NONLINEAR TERM OF THE NSE WITH CH TERM............./

// KERNEL TO CALC NONLINEAR TERM OF THE NSE WITH Vc TERM................../
static __global__ void calcNL_NSE_Vc_k(float *rhxK,float *rhyK,float *rhzK,
                            float *cK,float *LxK,float *LyK,float *LzK){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Stopper % index
  if(k>=2*NXP*NZP || i>=NY){return;}  int h=i*(2*NXP*NZP)+k;
  // Read
  float c=cK[h], dvx=LxK[h], dvy=LyK[h], dvz=LzK[h];
  // Parameter of the forcing
#if V2E_RCLIP
  float mu_fc=0.5*(mu_r-1.0)*v2e_rclip_cp1(c)/float(Re);
#else
  float mu_fc=0.5*(mu_r-1.0)*(c+1)/float(Re);
#endif
  // Compute and save
  rhxK[h]+=mu_fc*dvx;
  rhyK[h]+=mu_fc*dvy;
  rhzK[h]+=mu_fc*dvz; return;
}// END KERNEL TO CALC NONLINEAR TERM OF THE NSE WITH Vc TERM............./

// KERNEL TO CALC NONLINEAR TERM OF THE NSE WITH dt TERM................../
static __global__ void calcNL_NSE_dt_k(float *rhxK,float *rhyK,float *rhzK,
                            float *cK,float *dtxK,float *dtyK,float *dtzK){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Stopper % index
  if(k>=2*NXP*NZP || i>=NY){return;}  int h=i*(2*NXP*NZP)+k;
  // Read
  float c=cK[h], dvx=dtxK[h], dvy=dtyK[h], dvz=dtzK[h];
  // Parameter of the forcing
#if V2E_RCLIP
  float rh_fc=-0.5*(rho_r-1.0)*v2e_rclip_cp1(c);
#else
  float rh_fc=-0.5*(rho_r-1.0)*(c+1);
#endif
  // Compute and save
  rhxK[h]+=rh_fc*dvx;
  rhyK[h]+=rh_fc*dvy;
  rhzK[h]+=rh_fc*dvz; return;
}// END KERNEL TO CALC NONLINEAR TERM OF THE NSE WITH dt TERM............./

// KERNEL TO COMPUTE THE CUBE OF C......................................../
static __global__ void calc_c3_k(float *c3K,float *cK){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Stopper % index
  if(k>=2*NXP*NZP || i>=NY){return;}  int h=i*(2*NXP*NZP)+k;
  // Read
  float c=cK[h]; float c3=c*c*c; c3K[h]=c3; return; 
}// END KERNEL TO COMPUTE THE CUBE OF C.................................../

// KERNEL TO COMPUTE c3+=-(1.0+s_c)c....................................../
static __global__ void calc_vphiCH_k(float *c3K,float *cK){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Stopper % index
  if(k>=2*NXP*NZP || i>=NY){return;}  int h=i*(2*NXP*NZP)+k;
  // Read
  float c=cK[h];  c3K[h]+=-(1.0f+S_V_CH)*c;  return;   // SAVS(mode1): g=f'(c)-s_bar*c; BASE: -(1+s_c)c (bit-identical)
}// END KERNEL TO COMPUTE c3+=-(1.0+s_c)c................................./

// KERNEL TO COMPUTE 3c^2-1 (padded physical) for the V1'-CH Jrow........./
static __global__ void calc_jrow_k(float *oK,float *cK){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=2*NXP*NZP || i>=NY){return;}  int h=i*(2*NXP*NZP)+k;
  float c=cK[h]; oK[h]=3.0f*c*c-1.0f; return;
}// END KERNEL TO COMPUTE 3c^2-1........................................./

// KERNEL TO EXTRACT Jrow[i]=F[i,k=0].x after fftForward = mean of 3c^2-1 = 3*mean_xz(c^2)-1/
static __global__ void extract_jrow_k(float *J,float2 *F){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=NY){return;}
  J[i]=F[i*NXP*NZP].x; return;  // mean of 3c^2-1 = 3*mean_xz(c^2)-1 (calc_jrow already applied 3c^2-1)
}// END KERNEL TO EXTRACT JROW.........................................../


// KERNEL TO COMPUTE -u·nabla(c)........................................../
static __global__ void calc_conv_CH_k(float *uNc,float *uKx,float *uKy,  
		float *uKz,float *dcKx,float *dcKy,float *dcKz){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Stopper % index
  if(k>=2*NXP*NZP || i>=NY){return;}  int h=i*(2*NXP*NZP)+k;
  // Read
  float ux=uKx[h],uy=uKy[h],uz=uKz[h],dcx=dcKx[h],dcy=dcKy[h],dcz=dcKz[h];
  // Compute and save
  uNc[h]=(-ux*dcx-uy*dcy-uz*dcz);   return;
}// END KERNEL TO COMPUTE -u·nabla(c)...................................../

// KERNEL TO COMPUTE vphi................................................./
static __global__ void calc_vphi_k(float *c3K,float *LcK,float *cK){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Stopper % index
  if(k>=2*NX*NZ || i>=NY){return;}  int h=i*2*NX*NZ+k;
  // Read data  
  float Lc=LcK[h], c=cK[h], c3=c3K[h], vphi;
  // Compute
  vphi=c3-c-float(Cn)*float(Cn)*Lc; c3K[h]=vphi; return;
}// END KERNEL TO COMPUTE vphi............................................/

// KERNEL TO COMPUTE THE NL TERM OF THE CH EQUATION......................./
static __global__ void calc_rhc_k(float *rhc,float *aux1){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Stopper % index
  if(k>=2*NX*NZ || i>=NY){return;}  int h=i*2*NX*NZ+k;
  // Read data
  float Lc=rhc[h], uNc=aux1[h], rc;  
  // COMPUTE!
  rc=uNc+float(1.0/Pe)*Lc;
  // Write to vector
  rhc[h]=rc;   return;
}// END KERNEL TO COMPUTE THE NL TERM OF THE CH EQUATION................../


// KERNEL TO COMPUTE THE BC OF THE CH EQUATION............................/
static __global__ void calc_BC_CH_k(float *BC_p,float *c_p,float th_s){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Stopper % index
  if(k>=2*NXP*NZP || i>=4){return;} 
  // Auxiliary indexes
  int iy=(NY-1)*(i%2), iBC=i/2; int h=iy*(2*NXP*NZP)+k;
  // Related parameters
  float g_c=(-0.5*s_c/float(Cn*Cn));
  //g_c = g_c*(1.0+sqrtf(1.0-((4.0*Pe*Cn*Cn)/(d_im*dt*s_c*s_c))));
  // Read c prepare floats 
  float c=c_p[h],bc;
  // Angle in radians and the cosine
  double an_rad=double(th_s)*double(PI2)/double(360), csths=cos(an_rad);
  // Correct error because I donot trust myself 
  if(abs(csths)<1e-4){csths=0.0;} 
  // BCon for ch
  bc=0.5*sqrtf(2.0)*(1.0-c*c)*float(csths/double(Cn));
  // BCon for th
  if(iBC<1){ bc=bc*(g_c+(3.0*c*c-1)/float(Cn*Cn)); }  
  // Register
  BC_p[i*(2*NXP*NZP)+k]=bc;
}// END KERNEL TO COMPUTE THE BC OF THE CH EQUATION......................./



// KERNEL TO COMPUTE Cn*Cn*nabla2(c) - s_c*c............................../
static __global__ void wraprhc1_k(float *LapcK,float *cK){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Stopper % index
  if(k>=2*NX*NZ || i>=NY){return;}  int h=i*2*NX*NZ+k;
  // Read data
  float Lc=LapcK[h], c=cK[h]; 
  // Compute and save
  LapcK[h]=float(Cn)*float(Cn)*Lc-S_V_CH*c;   return;   // SAVS(mode1): -s_bar c; BASE: -s_c c (bit-identical)
}// END KERNEL TO COMPUTE Cn*Cn*nabla2(c) - s_c*c........................./


// KERNEL TO ASSEMBLE THE FULL RHS......................................../
static __global__ void wraprhs_k(float *LaK,float *nK,float *nn_1K){
  // Indexes of thread 
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;  
  // Stopper % index   
  if(k>=2*NX*NZ || i>=NY){return;}  int h=i*2*NX*NZ+k;
  // Read data
  float Lap=LaK[h], nn=nK[h], n_1=nn_1K[h]; 
  // Assemble data
  LaK[h]=float(dt/2.0)*(3.0*nn - n_1) + Lap;  return;
}// END KERNEL TO ASSEMBLE THE FULL RHS.................................../


// KERNEL TO ASSEMBLE THE FULL RHS OF CH................................../
static __global__ void wraprhc_k(float *rcK,float *cK,float *lcK,
                                   float *ncK,float *ncK_1,double *k0rc){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Stopper % index
  if(k>=2*NX*NZ || i>=NY){return;}  int h=i*2*NX*NZ+k;
  // Read data
  float c=cK[h], lc=lcK[h], nc=ncK[h], nc_1=ncK_1[h], rc; 
  // Compute the rhs
  rc=float(1.0/float(dt))*c-float(1.0-d_im)*lc/float(Pe)+0.5*(3*nc-nc_1);
  // P2(d) Phase A: additionally assemble the k=0 rhs in double precision
  // (k==0 is the real part of Fourier mode (kx=0,kz=0))
  if(k==0){k0rc[i]=double(c)/(double)dt-double(1.0-d_im)*double(lc)
             /(double)Pe+0.5*(3.0*double(nc)-double(nc_1));}
  // Record to vector
  rcK[h]=rc;   return;
}// END KERNEL TO ASSEMBLE THE FULL RHS OF CH............................./



// KERNEL TO COMPUTE THE CG OF THE BUBBLE................................./
static __global__ void wycg_k(float* ycg,float* Vl,float *cK,double *yK){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Index of interest
  int ix=k/(2*NZP), l=k%(2*NZP), h=i*(2*NXP*NZP)+k;
  // STOPPER AND INDEX
  if(l>=2*NZP || ix>=NXP || i>=NY){return;}
  // Case of l>=2*NZP-2
  if(l>=2*NZP-2){ycg[h]=0.0; Vl[h]=0.0; return;}
  // Read stuff
  float y=float(yK[i]); float c=cK[h]; float bbl=0.0;
  // Bubble?
  if(c>=0.0){bbl=1.0;}
  // Chebyshev cell width (trapezoidal weights on the wall-normal grid):
  // real volumes/centroids must weight each cell by its own dy, not LY/NY
  int im = i>0 ? i-1 : 0, ip = i<NY-1 ? i+1 : NY-1;
  float dy = 0.5f*float(yK[ip]-yK[im]);
  // CG and bubble (dy-weighted)
  Vl[h]=bbl*dy;    ycg[h]=y*bbl*dy;
}// END KERNEL TO COMPUTE THE CG OF THE BUBBLE............................/


// KERNEL TO COPY FROM THE 3D FIELD TO THE 2D PLANE......................./
static __global__ void wpln_k(float *c_pln,float *cch){
 // Indexes of thread
 int ix=blockIdx.x*blockDim.x+threadIdx.x;
 int i =blockIdx.y*blockDim.y+threadIdx.y;
 // Stopper
 if(ix>=NXP || i>=NY){return;}
 // Index of interest
 int l=NZP-1, h=i*(2*NXP*NZP)+ix*2*NZP+l, hpl=i*NXP + ix; 
 // Copy
 c_pln[hpl]=cch[h]; return;
}// END KERNEL TO COPY FROM THE 3D FIELD TO THE 2D PLANE................../




// KERNEL TO INITIALIZE THE CH FIELD (SPHERICAL CAP)..................../
static __global__ void add_drop_k(float* chK,double *yK,float th_s){
  // Indexes of thread
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  // Index of interest
  int ix=k/(2*NZP), l=k%(2*NZP), h=i*(2*NXP*NZP)+k;
  // STOPPER AND INDEX
  if(l>=2*NZP-2 || ix>=NXP || i>=NY){return;}
  // Angle
  double an_rd=double(th_s-90.0)*double(PI2)/double(360.0);
  double sn=sin(an_rd); float fc=1.0-float(sn); 
  // Radius
  float Rd=Rad*pow(2.0/(fc*fc*(3-fc)),1.0/3.0); float hg=-Rd*float(sn);
  // Initialize the auxiliary variables
  float y=(float(yK[i])-hg), z, x, cc;
  // Read the position
  x=float(ix)/float(NXP);  z=float(l)/float(2*NZP-2);
  // Compute the distance from the center
  x=float(LX)*(x-0.5);    z=float(LZ)*(z-0.5);   cc=x*x + y*y + z*z;
  // Radius distance
  cc=sqrtf(cc);  cc=(Rd-cc)/(sqrtf(2.0)*float(Cn)); 
  // Register to vector
  chK[h]=tanh(cc);   return;
}// END KERNEL TO INITIALIZE THE CH FIELD (SPHERICAL CAP)..............//



// KERNEL OF PADDING FORWARD............................................./
static __global__ void padForward_k(float2 *pad,float2 *u){
    // Indexes
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    int k = h%NZP; int j = h/(NXP*NZP);  int i = (h-j*NXP*NZP)/NZP;
    // Stopper
    if(h<NY*NXP*NZP){
        // Auxiliary functions
        float factor=1.0; float2 aux;   aux.x=0.0;    aux.y=0.0;
        if((i<NX/2 || i>NX-1) && k<NZ){
            // X indices                
            int ix=i<NX/2 ? i : i-NX/2;
            // Z indices
            int kx=k; int h =j*NX*NZ+ix*NZ+kx;
            // Write to aux
            aux=u[h]; aux.x*=factor; aux.y*=factor;
        }
    // Write to pad
    int hp=j*NXP*NZP+i*NZP+k;  pad[hp]=aux;
    }
}// END KERNEL OF FORWARD PADDING......................................../


// KERNEL OF PADDING BACKWARD............................................/
static __global__ void padBackward_k(float2 *u,float2 *pad){
    // Index of interest
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    int k = h%NZ; int j = h/(NX*NZ); int i = (h-j*NX*NZ)/NZ;
    // Continue only if you comply with conditions
    if(j<NY & i<NX & k<NZ){
        // Auxiliary
        float factor=1.0;  float2 aux;
        // X indices            
        int ip=i<NX/2 ? i : NXP + (i-NX);
        // Z indices
        int kp=k;  int hp=j*NXP*NZP+ip*NZP+kp; int h =j*NX*NZ+i*NZ+k;
        // Write to aux
        aux=pad[hp]; aux.x*=factor; aux.y*=factor;
        // Auxiliary function
        if(i==NX/2 || k==NZ-1){ aux.x=0.0; aux.y=0.0;}
        // Write to velocity 
        u[h]=aux;
    }
}// END KERNEL OF BACKWARD PADDING......................................./

// KERNEL OF PADDING BACKWARD BC........................................./
static __global__ void padBackward_BC_k(float2 *u,float2 *pad){
    // Index of interest
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    int k = h%NZ; int j = h/(NX*NZ); int i = (h-j*NX*NZ)/NZ;
    // Continue only if you comply with conditions
    if(j<4 & i<NX & k<NZ){
        // Auxiliary
        float factor=1.0;  float2 aux;
        // X indices
        int ip=i<NX/2 ? i : NXP + (i-NX);
        // Z indices
        int kp=k;  int hp=j*NXP*NZP+ip*NZP+kp; int h =j*NX*NZ+i*NZ+k;
        // Write to aux
        aux=pad[hp]; aux.x*=factor; aux.y*=factor;
        // Auxiliary function
        if(i==NX/2 || k==NZ-1){ aux.x=0.0; aux.y=0.0;}
        // Write to velocity
        u[h]=aux;
    }
}// END KERNEL OF BACKWARD PADDING BC..................................../




/*++++++++++++++++++++++++ INTERNAL FUNCTIONS ++++++++++++++++++++++++++*/
static vfield u_p, d1u_p, d2u_p, d3u_p, dc_p;
static float2 *aux1, *aux2, *aux3, *auxBC;
double *k0rc=NULL;
#if V2E_GBE && V2E_MODE==0
static float2 *g_gres=0;   // packed spectral: raw Lap[g] of the current step (residue, weight 1.0)
#endif
static float2 *c_p, *BC_p;
static float *wint;   // dedicated scratch for the M_int mass diagnostic (c+1)
static float *wintw;  // same, dy-weighted: (c+1)*dy_i per cell (M_int_w)
static float *wband;  // same, dy-weighted, interior band 0.5<y<LY-0.5 only (M_int_w_int)
static float *wones;  // ones vector for signed cublasSdot reductions
static float *jrowb=0;   // V1P-CH2: per-wall-row Jrow buffer
static float *wexL;   // scratch: max(c-1,0) per physical cell (liquid excess sum S_liq_ex)
static float *wexG;   // scratch: max(-1-c,0) per physical cell (gas excess sum S_gas_ex)
static float *wbandB; // scratch: (c+1)*dy in the bottom wall band y<=0.5 (M_int_w_bot)
static float *wbandT; // scratch: (c+1)*dy in the top wall band y>=LY-0.5 (M_int_w_top)
static float *cmaxd;  // device scalar: global max c over physical cells
static float *cmind;  // device scalar: global min c over physical cells
static float *c_pln;
static double *y;
static void calcNonlinear(vfield u,vfield d1u,vfield d2u,vfield d3u,float2 *cK,vfield dc);
static void calcNL_NSE_CH(vfield d1u,float2 *c,vfield dvp,float We);
static void calcNL_NSE_Vc(vfield d1u,float2 *c,vfield dvp);
static void calcNL_NSE_dt(vfield d1u,float2 *c,vfield dvp);
static void calc_c3(float2 *c3_p,float2 *c);
static void calc_vphiCH(float2 *c3_p,float2 *c);
static void calc_vphi(float2 *c3,float2 *Lc,float2 *c);
static void calc_conv_CH(float2 *c3_p,vfield u,vfield dc);
static void calc_rhc(float2 *rhc,float2 *aux1);
static void calc_BC_CH(float2 *BC_p,float2 *c_p,float th_s);
static void wraprhs(float2 *Lap,float2 *nn,float2 *nn_1);
static void wraprhc1(float2 *aux2,float2 *c);
static void wraprhc(float2 *rc,float2*c,float2 *lc,float2 *nc,float2 *nc_1);
static void wrapycg(float2 *ycg,float2 *bbl,float2 *c_p);
static void wrappln(float *c_pln,float2 *c_p);

/*+++++++++++++++++++++++++++++ WRAPPERS +++++++++++++++++++++++++++++++++*/
// WRAPPER OF CALC NONLINEAR.............................................../
static void calcNonlinear(vfield u,vfield d1u,vfield d2u,vfield d3u,
		float2 *cK,vfield dc){
    // Dimensions
    dim3 grid,block; block.x=block_size;
    grid.x=(2*NXP*NZP+block.x-1)/block.x;  grid.y=NY;
    // Call Kernel
    calcNonlinear_k<<<grid,block>>>
    ((float*)u.x,  (float*)u.y,  (float*)u.z  
    ,(float*)d1u.x,(float*)d1u.y,(float*)d1u.z
    ,(float*)d2u.x,(float*)d2u.y,(float*)d2u.z
    ,(float*)d3u.x,(float*)d3u.y,(float*)d3u.z
    ,(float*)dc.x, (float*)dc.y, (float*)dc.z,(float *)cK);          return;
}// END WRAPPER OF CALC NONLINEAR........................................../

// WRAPPER TO CALC NONLINEAR TERM OF THE NSE OF THE CH TERM................/
static void calcNL_NSE_CH(vfield d1u,float2 *c,vfield dvp,float We){
    // Dimensions
    dim3 grid,block; block.x=block_size;
    grid.x=(2*NXP*NZP+block.x-1)/block.x;  grid.y=NY;
    // Call Kernel
    calcNL_NSE_CH_k<<<grid,block>>>
    ((float *)d1u.x,(float *)d1u.y,(float *)d1u.z,(float *)c
    ,(float *)dvp.x,(float *)dvp.y,(float *)dvp.z,We);        return;
}// END WRAPPER TO CALC NONLINEAR TERM OF THE NSE OF THE CH TERM.........../

// WRAPPER TO CALC NONLINEAR TERM OF THE NSE OF THE Vc TERM................/
static void calcNL_NSE_Vc(vfield d1u,float2 *c,vfield dvp){
    // Dimensions
    dim3 grid,block; block.x=block_size;
    grid.x=(2*NXP*NZP+block.x-1)/block.x;  grid.y=NY;
    // Call Kernel
    calcNL_NSE_Vc_k<<<grid,block>>>
    ((float *)d1u.x,(float *)d1u.y,(float *)d1u.z,(float *)c
    ,(float *)dvp.x,(float *)dvp.y,(float *)dvp.z);        return;
}// END WRAPPER TO CALC NONLINEAR TERM OF THE NSE OF THE Vc TERM.........../

// WRAPPER TO CALC NONLINEAR TERM OF THE NSE OF THE dt TERM................/
static void calcNL_NSE_dt(vfield d1u,float2 *c,vfield dvp){
    // Dimensions
    dim3 grid,block; block.x=block_size;
    grid.x=(2*NXP*NZP+block.x-1)/block.x;  grid.y=NY;
    // Call Kernel
    calcNL_NSE_dt_k<<<grid,block>>>
    ((float *)d1u.x,(float *)d1u.y,(float *)d1u.z,(float *)c
    ,(float *)dvp.x,(float *)dvp.y,(float *)dvp.z);        return;
}// END WRAPPER TO CALC NONLINEAR TERM OF THE NSE OF THE dt TERM.........../

// WRAPPER TO CALCULATE c3................................................./
static void calc_c3(float2 *c3_p,float2 *c){
    // Dimensions
    dim3 grid,block; block.x=block_size;
    grid.x=(2*NXP*NZP+block.x-1)/block.x;  grid.y=NY;
    // Call kernel
    calc_c3_k<<<grid,block>>>((float *)c3_p,(float *)c); return;
}// END WRAPPER TO CALCULATE c3............................................/

// WRAPPER TO COMPUTE 3c^2-1 (padded physical).............................../
static void calc_jrow(float2 *scr,float2 *c){
    dim3 grid,block; block.x=block_size;
    grid.x=(2*NXP*NZP+block.x-1)/block.x; grid.y=NY;
    calc_jrow_k<<<grid,block>>>((float*)scr,(float*)c); return;
}// END WRAPPER TO COMPUTE 3c^2-1.........................................../

// WRAPPER TO EXTRACT Jrow[NY] from the k=0 mode after fftForward.........../
static void extract_jrow(float *J,float2 *F){
    dim3 grid,block; block.x=block_size;
    grid.x=(NY+block.x-1)/block.x; grid.y=1;
    extract_jrow_k<<<grid,block>>>(J,F); return;
}// END WRAPPER TO EXTRACT JROW............................................/


// WRAPPER TO CALCULATE c3+=-(1.0+s_c)*c.................................../
static void calc_vphiCH(float2 *c3_p,float2 *c){
    // Dimensions
    dim3 grid,block; block.x=block_size;
    grid.x=(2*NXP*NZP+block.x-1)/block.x;  grid.y=NY;
    // Call kernel
    calc_vphiCH_k<<<grid,block>>>((float *)c3_p,(float *)c); return;
}// END WRAPPER TO CACULATE c3+=-(1.0+s_c)*c.............................../

// WRAPPER TO CALCULATE -u·nabla(c)......................................../
static void calc_conv_CH(float2 *c3_p,vfield u,vfield dc){
    // Dimensions
    dim3 grid,block; block.x=block_size;
    grid.x=(2*NXP*NZP+block.x-1)/block.x;  grid.y=NY;
    // Call kernel
    calc_conv_CH_k<<<grid,block>>>((float *)c3_p,
		(float*)u.x,  (float*)u.y,  (float*)u.z,
		(float*)dc.x, (float*)dc.y, (float*)dc.z); return;
}// END WRAPPER TO CALCULATE -u·nabla(c).................................../

// WRAPPER TO CALCULATE vphi and save to first vector....................../
static void calc_vphi(float2 *c3,float2 *Lc,float2 *c){
   // DIMENSIONS
   dim3 grid,block; block.x=block_size;
   grid.x=(2*NX*NZ+block.x-1)/block.x;  grid.y=NY;    	
   // Call kernel
   calc_vphi_k<<<grid,block>>>((float *)c3,(float *)Lc,(float *)c); return;
}// END WRAPPER TO CALCULATE vphi and save to first vector................./

// WRAPPER TO CALCULATE rhc=aux1+(1/Pe)*rhc................................/
static void calc_rhc(float2 *rhc,float2 *aux1){
   // DIMENSIONS
   dim3 grid,block; block.x=block_size;
   grid.x=(2*NX*NZ+block.x-1)/block.x;  grid.y=NY;
   // Call kernel
   calc_rhc_k<<<grid,block>>>((float *)rhc,(float *)aux1); return;
}// END WRAPPER TO CALCULATE rhc=aux1+(1/Pe)*rhc.........................../

// WRAPPER TO CALCULATE BC................................................./
static void calc_BC_CH(float2 *BC_p,float2 *c_p,float th_s){
   // DIMENSIONS
   dim3 grid,block; block.x=block_size;
   grid.x=(2*NXP*NZP+block.x-1)/block.x;  grid.y=4;
   // Call kernel
   calc_BC_CH_k<<<grid,block>>>((float *)BC_p,(float *)c_p,th_s); return;
}// END WRAPPER TO CALCULATE BC............................................/


// WRAPPER TO CALCULATE Cn*Cn*nabla2(c) - s_c*c............................/
static void wraprhc1(float2 *aux1,float2 *c){
   // DIMENSIONS
   dim3 grid,block; block.x=block_size;
   grid.x=(2*NX*NZ+block.x-1)/block.x;  grid.y=NY;
   // Call kernel
   wraprhc1_k<<<grid,block>>>((float*)aux1,(float*)c); return;
}// END WRAPPER TO CALCULATE Cn*Cn*nabla2(c) - s_c*c......................./

// WRAPPER TO ADD UP THE RHS OF C........................................../
static void wraprhc(float2 *rc,float2*c,float2 *lc,float2 *nc,float2 *nc_1){
   // DIMENSIONS
   dim3 grid,block; block.x=block_size;
   grid.x=(2*NX*NZ+block.x-1)/block.x;  grid.y=NY;
   // Call kernel
   wraprhc_k<<<grid,block>>>((float*)rc,(float*)c,(float*)lc,
		             (float*)nc,(float*)nc_1,k0rc); return;
}// END WRAPPER TO ADD UP THE RHS OF C...................................../

#if V2E_GBE && V2E_MODE==0
// GBE KERNEL: wraprhc + residue (1/Pe)*Lap[g(c^n)] at weight 1.0 (no AB2)......
static __global__ void wraprhc_gbe_k(float *rcK,float *cK,float *lcK,
                                   float *ncK,float *ncK_1,double *k0rc,float *gresK){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  if(k>=2*NX*NZ || i>=NY){return;}  int h=i*2*NX*NZ+k;
  float c=cK[h], lc=lcK[h], nc=ncK[h], nc_1=ncK_1[h], rc;
  rc=float(1.0/float(dt))*c-float(1.0-d_im)*lc/float(Pe)+0.5*(3*nc-nc_1)
     +float(1.0/Pe)*gresK[h];
  if(k==0){k0rc[i]=double(c)/(double)dt-double(1.0-d_im)*double(lc)
             /(double)Pe+0.5*(3.0*double(nc)-double(nc_1))
             +double(gresK[h])/(double)Pe;}
  rcK[h]=rc;   return;
}// END GBE KERNEL..........................................................

static void wraprhc_gbe(float2 *rc,float2*c,float2 *lc,float2 *nc,float2 *nc_1,float2 *gres){
   dim3 grid,block; block.x=block_size;
   grid.x=(2*NX*NZ+block.x-1)/block.x;  grid.y=NY;
   wraprhc_gbe_k<<<grid,block>>>((float*)rc,(float*)c,(float*)lc,
		     (float*)nc,(float*)nc_1,k0rc,(float*)gres); return;
}// END GBE WRAPPER.........................................................
#endif

// WRAPPER OF ASEMBLE OF RHS.............................................../
static void wraprhs(float2 *Lap,float2 *nn,float2 *nn_1){
   // DIMENSIONS
   dim3 grid,block; block.x=block_size;
   grid.x=(2*NX*NZ+block.x-1)/block.x;  grid.y=NY;
   // Call kernel
  wraprhs_k<<<grid,block>>>((float*)Lap,(float*)nn,(float*)nn_1); return;
}// END WRAPPER OF ASEMBLE OF RHS........................................../

// WRAPPER TO COMPUTE THE POSITION OF THE CG OF THE BUBBLE................./
static void wrapycg(float2 *ycg,float2 *bbl,float2 *c_p){
   // Dimensions
   dim3 grid,block; block.x=block_size;
   grid.x=(2*NXP*NZP+block.x-1)/block.x;  grid.y=NY;
   // Call kernel
   wycg_k<<<grid,block>>>((float*)ycg,(float*)bbl,(float*)c_p,y);return;
}// END WRAPPER TO COMPUTE THE POSITION OF THE CG OF THE BUBBLE............/

// KERNEL FOR SPURIOUS-CURRENT DIAGNOSTICS (measurement only, no math change) /
// Physical padded space, same grid/indexing as wycg_k:
//   A = |u|^2,  B = (1-c^2)|u|^2,  C = (1-c^2)
//   G = max(c-1,0), H = max(-1-c,0)  (c-saturation excess, physical cells only)
// plus global cmax/cmin over physical cells via atomic float max/min
__device__ inline void atomicMaxF(float* addr,float v){
  int* a=(int*)addr; int old=*a, assumed;
  do{ assumed=old; old=atomicCAS(a,assumed,__float_as_int(fmaxf(v,__int_as_float(assumed)))); }while(assumed!=old);
}
__device__ inline void atomicMinF(float* addr,float v){
  int* a=(int*)addr; int old=*a, assumed;
  do{ assumed=old; old=atomicCAS(a,assumed,__float_as_int(fminf(v,__int_as_float(assumed)))); }while(assumed!=old);
}
static __global__ void wdiag_k(float* A,float* B,float* C,float* D,float* E,float* F,
		float* G,float* H,float* I,float* J,
		float* uxK,float* uyK,float* uzK,float* cK,double* yK,float* cmaxp,float* cminp){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  int i=blockIdx.y*blockDim.y+threadIdx.y;
  int ix=k/(2*NZP), l=k%(2*NZP), h=i*(2*NXP*NZP)+k;
  if(l>=2*NZP || ix>=NXP || i>=NY){return;}
  if(l>=2*NZP-2){A[h]=0.0f; B[h]=0.0f; C[h]=0.0f; D[h]=0.0f; E[h]=0.0f; F[h]=0.0f; G[h]=0.0f; H[h]=0.0f; I[h]=0.0f; J[h]=0.0f; return;}
  float ux=uxK[h], uy=uyK[h], uz=uzK[h], c=cK[h];
  float u2=ux*ux+uy*uy+uz*uz;
  float w=1.0f-c*c;
  // same trapezoid dy weights as wycg_k (Chebyshev wall-normal grid)
  int im = i>0 ? i-1 : 0, ip = i<NY-1 ? i+1 : NY-1;
  float dy = 0.5f*float(yK[ip]-yK[im]);
  // interior band in FIXED PHYSICAL y (resolution-independent): 0.5 < y < LY-0.5
  float yphys = float(yK[i]);
  bool inband = (yphys > 0.5f) && (yphys < (float)LY - 0.5f);
  A[h]=u2; B[h]=w*u2; C[h]=w; D[h]=c+1.0f; E[h]=(c+1.0f)*dy;
  F[h]= inband ? (c+1.0f)*dy : 0.0f;
  I[h]= (yphys <= 0.5f) ? (c+1.0f)*dy : 0.0f;
  J[h]= (yphys >= (float)LY - 0.5f) ? (c+1.0f)*dy : 0.0f;
  G[h]=fmaxf(c-1.0f,0.0f); H[h]=fmaxf(-1.0f-c,0.0f);
  atomicMaxF(cmaxp,c); atomicMinF(cminp,c); return;
}
// Wrapper: launch kernel + cublas reductions on the EXISTING handle, then
// hand the reduced values to mod_io (wrt_diag owns only the file write)
static void wrapdiag(float* A,float* B,float* C,float* D,float* E,float* F,vfield u_p,float2* c_p){
  dim3 grid,block; block.x=block_size;
  grid.x=(2*NXP*NZP+block.x-1)/block.x; grid.y=NY;
  float cmax_init=-3.402823466e38f, cmin_init=3.402823466e38f;
  CHECK_CUDART(cudaMemcpy(cmaxd,&cmax_init,sizeof(float),cudaMemcpyHostToDevice));
  CHECK_CUDART(cudaMemcpy(cmind,&cmin_init,sizeof(float),cudaMemcpyHostToDevice));
  wdiag_k<<<grid,block>>>(A,B,C,D,E,F,wexL,wexG,wbandB,wbandT,(float*)u_p.x,(float*)u_p.y,(float*)u_p.z,(float*)c_p,y,cmaxd,cmind);
  cublasHandle_t h=getCublasHandle();
  const size_t Nfull=(size_t)NY*NXP*2*NZP;
  if(Nfull>(size_t)2147483647){fprintf(stderr,"\n ERROR: diag reduction count %zu exceeds int32 cublas API limit -- aborting\n",Nfull); exit(1);}
  int N=(int)Nfull, imax=0; float amax=0.0f, I1=0.0f, I0=0.0f, Mplus=0.0f, Mplus_w=0.0f, Mplus_wi=0.0f;
  cublasCheck(cublasIsamax(h,N,A,1,&imax),"Isamax");
  CHECK_CUDART(cudaMemcpy(&amax,A+(imax-1),sizeof(float),cudaMemcpyDeviceToHost));
  if(!(amax>=0.0f) || isnan(amax)){
    fprintf(stderr,"\n ERROR: diag umax invalid (max |u|^2 entry = %g) -- aborting\n",(double)amax);
    exit(1);
  }
  float umax=sqrtf(amax);
  cublasCheck(cublasSasum(h,N,B,1,&I1),"SasumB");
  cublasCheck(cublasSasum(h,N,C,1,&I0),"SasumC");
  cublasCheck(cublasSasum(h,N,D,1,&Mplus),"SasumD");
  cublasCheck(cublasSasum(h,N,E,1,&Mplus_w),"SasumE");
  cublasCheck(cublasSasum(h,N,F,1,&Mplus_wi),"SasumF");
  // Signed (algebraic) reductions over the same arrays, via cublasSdot with a
  // ones vector: removes the cublasSasum absolute-value ambiguity at |c|>1
  float I1s=0.0f, I0s=0.0f, Mplus_ws=0.0f;
  cublasCheck(cublasSdot(h,N,B,1,wones,1,&I1s),"SdotB_signed");
  cublasCheck(cublasSdot(h,N,C,1,wones,1,&I0s),"SdotC_signed");
  cublasCheck(cublasSdot(h,N,E,1,wones,1,&Mplus_ws),"SdotE_signed");
  // c-saturation diagnostics: global cmax/cmin over physical cells + excess sums
  float cmax=0.0f, cmin=0.0f, S_liq_ex=0.0f, S_gas_ex=0.0f;
  CHECK_CUDART(cudaMemcpy(&cmax,cmaxd,sizeof(float),cudaMemcpyDeviceToHost));
  CHECK_CUDART(cudaMemcpy(&cmin,cmind,sizeof(float),cudaMemcpyDeviceToHost));
  cublasCheck(cublasSasum(h,N,wexL,1,&S_liq_ex),"SasumG");
  cublasCheck(cublasSasum(h,N,wexG,1,&S_gas_ex),"SasumH");
  float Mplus_wb=0.0f, Mplus_wt=0.0f;
  cublasCheck(cublasSasum(h,N,wbandB,1,&Mplus_wb),"SasumI");
  cublasCheck(cublasSasum(h,N,wbandT,1,&Mplus_wt),"SasumJ");
  if(!(I0>0.0f) || isnan(I0)){
    fprintf(stderr,"\n ERROR: diag I0 invalid (%g) -- aborting\n",(double)I0);
    exit(1);
  }
  setDiagVals(umax,sqrtf(I1/I0),I0,Mplus,Mplus_w,Mplus_wi,I1s,I0s,Mplus_ws,
              cmax,cmin,S_liq_ex,S_gas_ex,Mplus_wb,Mplus_wt);
  return;
}

// WRAPPER TO COPY FROM THE WHOLE 3D FIELD TO THE PLANE VECTOR............./
static void wrappln(float *c_pln,float2 *c_p){
   // Dimensions
   dim3 grid,block; block.x=block_size;
   grid.x=(NXP+block.x-1)/block.x; grid.y=NY;
   // Call kernel
   wpln_k<<<grid,block>>>(c_pln,(float *)c_p); return;
}// END WRAPPER TO COPY FROM THE WHOLE 3D FIELD TO THE PLANE VECTOR......../


// GUIDE
// d1u_p.x -> du/dy;     d1u_p.y -> du/dz;     d1u_p.z -> dv/dx
// d2u_p.x -> dv/dz;     d2u_p.y -> dw/dx;     d2u_p.z -> dw/dy



/*+++++++++++++++++++++++ MAIN FUNCTIONS NONLINEAR +++++++++++++++++++++++*/
// INITIALIZE NONLINEAR TERMS............................................../
void init_nonlinear(vfield du,float2 *rhc,float2 *rux,vfield u,float2 *c,
 float2 *ux,float *flag,float2 *th_BC,float2 *ch_BC,vfield ub,float Bo,float We,float th_s){
 // OLD CALCULATION OF THE NON-LINEAR TERM································
 // 1. Compute the wall-normal derivative 
 derivy(du.x,u.x);         derivy(du.y,u.y);          derivy(du.z,u.z); 
 // 2. Pad forward the velocity and c
 padForward(u_p.x,u.x);    padForward(u_p.y,u.y);    
 padForward(u_p.z,u.z);    padForward(c_p,c);
 // 3. Pad forward the wall-normal derivative of the velocity 
 padForward(d1u_p.x,du.x); padForward(d2u_p.z,du.z);
 padForward(d3u_p.y,du.y);
 // 4. Calculate the streamwise derivative
 derivx(du.x,u.x);         derivx(du.y,u.y);         derivx(du.z,u.z); 
 padForward(d1u_p.z,du.y); padForward(d2u_p.y,du.z);  
 padForward(d3u_p.x,du.x); 
 // 5. Calculate the spanwise   derivative
 derivz(du.x,u.x);         derivz(du.y,u.y);         derivz(du.z,u.z);
 padForward(d1u_p.y,du.x); padForward(d2u_p.x,du.y);  
 padForward(d3u_p.z,du.z);
 // 6. Derivative of c
 derivx(du.x,c);           derivy(du.y,c);          derivz(du.z,c);
 padForward(dc_p.x,du.x);  padForward(dc_p.y,du.y); padForward(dc_p.z,du.z);
 fftBackward(dc_p.x);      fftBackward(dc_p.y);     fftBackward(dc_p.z);
 // 7. fftBackward of u & c
 fftBackward(u_p.x);       fftBackward(u_p.y);      
 fftBackward(u_p.z);       fftBackward(c_p);   
 // 8. fftBackward of d1
 fftBackward(d1u_p.x);     fftBackward(d1u_p.y);    fftBackward(d1u_p.z);   
 // 9. fftBackward of d2
 fftBackward(d2u_p.x);     fftBackward(d2u_p.y);    fftBackward(d2u_p.z);
 // 10.fftBackward of d3
 fftBackward(d3u_p.x);     fftBackward(d3u_p.y);    fftBackward(d3u_p.z);
 // 11.Calc Nonlinear (u x w only) and save it in d1u_p (d2u_p&d3u_p r free)
 calcNonlinear(u_p,d1u_p,d2u_p,d3u_p,c_p,dc_p);
 // NEW CALCULATION OF mu(c)·nabla(u)········································
 // 12.Compute the laplacian of each velocity component
 Laplacian(du.x,u.x);     Laplacian(du.y,u.y);     Laplacian(du.z,u.z);
 padForward(d2u_p.x,du.x);padForward(d2u_p.y,du.y);padForward(d2u_p.z,du.z);
 fftBackward(d2u_p.x);    fftBackward(d2u_p.y);    fftBackward(d2u_p.z);
 // 13.Add to the rhs of the NSE + mu_fc·c·nabla(u)
 calcNL_NSE_Vc(d1u_p,c_p,d2u_p);
 // NEW CALCULATION OF rho(c)*dudt··········································
 derivt(du.x,u.x,ub.x);   derivt(du.y,u.y,ub.y);   derivt(du.z,u.z,ub.z);
 padForward(d2u_p.x,du.x);padForward(d2u_p.y,du.y);padForward(d2u_p.z,du.z);
 fftBackward(d2u_p.x);    fftBackward(d2u_p.y);    fftBackward(d2u_p.z);
 // 13.Add to the rhs of the NSE + rho_fc·c·dudt
 calcNL_NSE_dt(d1u_p,c_p,d2u_p);
 // NEW CALCULATION OF THE c·nabla(phi)··································
 // 16.Calculate c3=c*c*c, pass it to spectral space and save to aux1
 calc_c3(d3u_p.x,c_p);   copyBufferP(d2u_p.x,d3u_p.x); 
 fftForward(d2u_p.x);    padBackward(aux1,d2u_p.x);
 // 17.Calculate Lap(c), save it to aux2. Compute vphi and save to aux1
 Laplacian(aux2,c);       calc_vphi(aux1,aux2,c); 
 // 18.Compute the derivatives of vphi and save to du
 derivx(du.x,aux1);       derivy(du.y,aux1);       derivz(du.z,aux1); 
 // 19.Padd and pass it to physical space
 padForward(d2u_p.x,du.x);padForward(d2u_p.y,du.y);padForward(d2u_p.z,du.z);
 fftBackward(d2u_p.x);    fftBackward(d2u_p.y);    fftBackward(d2u_p.z);
 // 20.Add to the rhs of the NSE - Up·c·nabla(phi); capillary slot = We
 calcNL_NSE_CH(d1u_p,c_p,d2u_p,We);  
 // NONLINEAR TERM FOR THE NSE··········································
 // 21.fftForward  of rhs
 fftForward(d1u_p.x);      fftForward(d1u_p.y);     fftForward(d1u_p.z);    
 // 22.Pad Backward the rhs
 padBackward(du.x,d1u_p.x);padBackward(du.y,d1u_p.y);
 padBackward(du.z,d1u_p.z);
 // 23.Copy the 0,0 rhs.x to rux, and introduce the constant press grad
 // dim3 block,grid; block.x=block_size; 
 // block.x=block_size; grid.x=(NY+block.x-1)/block.x; grid.y=1;
 // copyux_k<<<grid,block>>>(rux,du.x,u.x,ux);  
 // NONLINEAR TERM OF THE CH EQUATION···································
 // V1P-CH2: Jrow[i] = 3*mean_xz(c^2)-1 per wall row (k=0 mode of 3c^2-1);
 // uploaded to mod_linear for the implicit chain passes in LU_ch
 calc_jrow(d3u_p.y,c_p); fftForward(d3u_p.y); extract_jrow(jrowb,d3u_p.y); set_jrow_dev(jrowb);
#if V1P2_PDIAG
 { if(g_v1p2_step==0||g_v1p2_step==1||g_v1p2_step==3||g_v1p2_step==7){ char fn[600]; sprintf(fn,"%spdiag_j.txt",OUT); FILE*f=fopen(fn,"a");
   float *jh=(float*)malloc(NY*sizeof(float)); CHECK_CUDART(cudaMemcpy(jh,jrowb,NY*sizeof(float),cudaMemcpyDeviceToHost));
   fprintf(f,"# step %d t %.6g J(y):\n",g_v1p2_step,(double)g_v1p2_t);
   for(int i=0;i<NY;i++) fprintf(f,"%.8g%c",jh[i],(i%8==7)?'\n':' ');
   fclose(f); free(jh); } }
#endif
#if V2E_MODE==2
 v2e_s0_update(c_p);   // S0: per-step s0 = max(s_c, 0.5*max|3c^2-1|)
#endif
 // 24.Add to c3_p += -(1+s_c)*c_p, pass it to spectral
 calc_vphiCH(d3u_p.x,c_p); fftForward(d3u_p.x); padBackward(aux1,d3u_p.x);
 // V1P-CH2 explicit side: mu -= J(y)*dc at k!=0 (dc_k=c_k there; k=0 bit-identical to base)
 // 25.Compute the Laplacian of Lap[c3-(1.0+s_c)c] save to rhc
 Laplacian(rhc,aux1);
#if V2E_GBE && V2E_MODE==0
 copyBuffer(g_gres,rhc);           // GBE: stash raw Lap[g]; added at weight 1.0 in wraprhc_gbe
#endif
#if V2E_MODE==1
 v2e_set_rhs1(rhc);                 // SAVP: rhs1=(1/Pe)Lap[f'(c^n)] for the eta split
 v2e_stash_fpc(c_p);               // SAVP: stash f'(c^n) and c^n (physical) for eta
 if(!v2e_r_inited()) v2e_r_init(c_p);   // SAVP: r from the IC at startup
#endif
 // 26.Compute the convective term -u·nabla(c). Save to c3_p & aux1
 calc_conv_CH(d3u_p.x,u_p,dc_p); fftForward(d3u_p.x);
 padBackward(aux1,d3u_p.x);
#if V2E_ENERGY
 v2e_stash_conv(aux1);             // informational exchange term <mu,u.grad c>
#endif
 // 27.Construct the final hc as rhc=-u·nabla(c)+(1/Pe)*rhc
#if V2E_MODE==1
 copyBuffer(rhc,aux1);             // SAVP: AB2 memory carries the advection only
#elif V2E_GBE
 copyBuffer(rhc,aux1);             // GBE: AB2 memory carries the advection only; residue added separately
#else
 calc_rhc(rhc,aux1);
#endif
 // NONLINEAR BCON FOR THE CH EQUATIONS.................................
 // 28.Compute the Bcon and save to auxBC
 calc_BC_CH(BC_p,c_p,th_s); fftForwardBC(BC_p); padBackwardBC(auxBC,BC_p);
 // 29.Copy to the vectors the corresponding BCon
 CHECK_CUDART(cudaMemcpy(th_BC,auxBC,        2*NX*NZ*sizeof(float2),cudaMemcpyDeviceToDevice));
 CHECK_CUDART(cudaMemcpy(ch_BC,auxBC+2*NX*NZ,2*NX*NZ*sizeof(float2),cudaMemcpyDeviceToDevice));
 // OUTPUTS·····························································
 // 30.Output to the mean profile file (io_mp.txt) if flag[0]>0  
 if(flag[2]>0.0){wrappln(c_pln,c_p); wrt_pln(c_pln,flag,th_s,Bo);}
 if(flag[1]>0.0){wrapycg(d2u_p.x,d2u_p.y,c_p); wrt_ycg(d2u_p.x,d2u_p.y,flag,th_s,Bo);
   // spurious-current diagnostics (measurement only): reuse the d2u_p pads
   // as scratch A,B,C (free after wrt_ycg); u_p and c_p are physical here
   wrapdiag((float*)d2u_p.x,(float*)d2u_p.y,(float*)d2u_p.z,wint,wintw,wband,u_p,c_p);
   wrt_diag(flag,We);
 }
 //if(flag[0]>0.0){
  // 30.1 Call kernel to write to io_mpr.txt file
  // wrt_mp(ux,flag);  
 //}// end if
 // 31.Output to the rms profile file (io_rms.txt) if flag[1]>0
 //if(flag[1]>0.0){
  // 31.0 Compute the (u-mean(u))^2 and save to dyu_p
  //wraprms(d2u_p,u_p,ux); 
  // 31.1 Perform the Forward fft
  //fftForward(d2u_p.x);      fftForward(d2u_p.y);     fftForward(d2u_p.z);
  // 31.2 Call kernel to write to io_rms.txt file
  //wrt_rms(d2u_p,flag); 
 //}// end if
 // ADAPT TO WALL-NORMAL FORMULATION···································
 // 32.Compute the derivative of hx and hz wrt y. Save to aux1, aux2
 derivy(aux1,du.x);         derivy(aux2,du.z);
 // 33.Compute the final rhs for phi and g: dxu_p.x, dxu_p.z
 get_hp_hg(du.x,du.y,du.z,aux1,aux2);
}// END INITIALIZE NONLINEAR TERMS........................................./



// NONLINEAR FUNCTION....................................................../
void nonlinear(vfield u,float2*c,float2*ux,vfield rhs,float2*rhc,float2 *rux
   ,float2*p,float2*g,float2*hp,float2*hg,float2*hc,float2*hux,float* flag
   ,float2 *th_BC,float2 *ch_BC,vfield ub,float Bo,float We,float th_s){
 // STEP 0. Compute the rhs and u at this time step      save old u !!!
 init_nonlinear(rhs,rhc,rux,u,c,ux,flag,th_BC,ch_BC,ub,Bo,We,th_s); 
 copyVfield(ub,u);    
 // STEP 1. Compute the laplacian of phi, g, Save to u.x,u.z
 compLap(u.x,p);        compLap(u.z,g);             
 // STEP 2. Asemble the rhs of the phi, g, and save to u!
 wraprhs(u.x,rhs.x,hp); wraprhs(u.z,rhs.z,hg); 
 // STEP 4. Copy the new non-linear terms to hp, hg
 copyBuffer(hp,rhs.x);  copyBuffer(hg,rhs.z); 
 // STEP 5. Assemble rhs of ux and save it to rux, save to hux old rux
 // rhsux(rux,hux,ux);    
 // STEP 6. Compute nabla2(c) -> aux1 (only if d_im<1)
 if(d_im<0.999999999999){
 Laplacian(aux1,c); 
 // Step 7. Compute Cn*Cn*nabla2(c)-s_c*c -> aux1
 wraprhc1(aux1,c); 
 // Step 8. Compute nabla2(aux1)
 Laplacian(aux2,aux1);}
 else{float2 uu; uu.x=0.0; uu.y=0.0;  uniformVec(aux2,uu);}
 // Step 9. Assemble the rhc= c/dt - aux2*(1-d_im)/Pe+0.5*(3*rhc-hc). 
 // Save it to aux3
#if V2E_GBE && V2E_MODE==0
 wraprhc_gbe(aux3,c,aux2,rhc,hc,g_gres);
#else
 wraprhc(aux3,c,aux2,rhc,hc);
#endif
 // k=0 budget meter (measurement only, mod_meter.cu): gather this step's
 // k=0 strips (c, N_t, N_{t-1}, aux2, assembled rhs, wall BC at t)
 k0_meter_hookA(c,rhc,hc,aux2,aux3,th_BC,ch_BC);
 // Step 10.Copy the new non-linear term to hc and the new rhs to rhc
 copyBuffer(hc,rhc);     copyBuffer(rhc,aux3);              return;
}// END NONLINEAR FUNCTION................................................./








// KERNEL TO FILL THE ONES VECTOR FOR SIGNED SDOT REDUCTIONS................/
static __global__ void wsetones_k(float *o,size_t n){
  size_t i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){o[i]=1.0f;} return;
}// END KERNEL TO SET ONES................................................../

// SET NONLINEAR........................................................./
void setNonlinear(double *y_h){
  // Stuff
  CHECK_CUDART(cudaMalloc(&y ,NY*sizeof(double)));
  CHECK_CUDART(cudaMemcpy(y,y_h,NY*sizeof(double),cudaMemcpyHostToDevice));	
  // Setting the size of buffers
  size_t size_pad=NY*NXP*NZP*sizeof(float2);  
  // Allocate the fields c_p c3_p
  CHECK_CUDART(cudaMalloc(&c_p,size_pad));
  // Allocate u_p 
  CHECK_CUDART(cudaMalloc(&u_p.x,size_pad));
  CHECK_CUDART(cudaMalloc(&u_p.y,size_pad));
  CHECK_CUDART(cudaMalloc(&u_p.z,size_pad));
  // Allocate derivatives 1
  CHECK_CUDART(cudaMalloc(&d1u_p.x,size_pad)); // d1u_p.x -> du/dy
  CHECK_CUDART(cudaMalloc(&d1u_p.y,size_pad)); // d1u_p.y -> du/dz
  CHECK_CUDART(cudaMalloc(&d1u_p.z,size_pad)); // d1u_p.z -> dv/dx
  // Allocate derivatives 2
  CHECK_CUDART(cudaMalloc(&d2u_p.x,size_pad)); // d2u_p.x -> dv/dy
  CHECK_CUDART(cudaMalloc(&d2u_p.y,size_pad)); // d2u_p.y -> dw/dx
  CHECK_CUDART(cudaMalloc(&d2u_p.z,size_pad)); // d2u_p.z -> dw/dy
  // Allocate derivatives 3
  CHECK_CUDART(cudaMalloc(&d3u_p.x,size_pad)); // d3u_p.x -> du/dx
  CHECK_CUDART(cudaMalloc(&d3u_p.y,size_pad)); // d3u_p.y -> dv/dy
  CHECK_CUDART(cudaMalloc(&d3u_p.z,size_pad)); // d3u_p.z -> dw/dz
  // Allocate derivatives of c
  CHECK_CUDART(cudaMalloc(&dc_p.x,size_pad));  // dc_p.x  -> dc/dx
  CHECK_CUDART(cudaMalloc(&dc_p.y,size_pad));  // dc_p.y  -> dv/dy
  CHECK_CUDART(cudaMalloc(&dc_p.z,size_pad));  // dc_p.z  -> dw/dz
  // Allocate for a plane plot
  size_pad=NY*NXP*sizeof(float);
  CHECK_CUDART(cudaMalloc(&c_pln,size_pad));
  // Allocate auxiliary spectral field vectors
  size_pad=NY*NX*NZ*sizeof(float2);
  CHECK_CUDART(cudaMalloc(&aux1,size_pad));
  CHECK_CUDART(cudaMalloc(&aux2,size_pad));  
  CHECK_CUDART(cudaMalloc(&aux3,size_pad)); 
  CHECK_CUDART(cudaMalloc(&k0rc,NY*sizeof(double)));
#if V2E_GBE && V2E_MODE==0
  CHECK_CUDART(cudaMalloc(&g_gres,(size_t)NY*NX*NZ*sizeof(float2)));
#endif
  CHECK_CUDART(cudaMalloc(&jrowb,NY*sizeof(float)));
  // Allocate auxiliary vectors for the BC's
  size_pad=4*NXP*NZP*sizeof(float2);
  CHECK_CUDART(cudaMalloc(&BC_p,size_pad));
  size_pad=4*NX*NZ*sizeof(float2);
  CHECK_CUDART(cudaMalloc(&auxBC,size_pad));
  // Dedicated scratch for the M_int mass diagnostic: (c+1) per physical cell
  size_pad=(size_t)NY*NXP*2*NZP*sizeof(float);
  CHECK_CUDART(cudaMalloc(&wint,size_pad));
  CHECK_CUDART(cudaMalloc(&wintw,size_pad));
  CHECK_CUDART(cudaMalloc(&wband,size_pad));
  CHECK_CUDART(cudaMalloc(&wones,size_pad));
  CHECK_CUDART(cudaMalloc(&wexL,size_pad));
  CHECK_CUDART(cudaMalloc(&wexG,size_pad));
  CHECK_CUDART(cudaMalloc(&wbandB,size_pad));
  CHECK_CUDART(cudaMalloc(&wbandT,size_pad));
  CHECK_CUDART(cudaMalloc(&cmaxd,sizeof(float)));
  CHECK_CUDART(cudaMalloc(&cmind,sizeof(float)));
  {const size_t Nw=(size_t)NY*NXP*2*NZP; dim3 b; b.x=block_size; dim3 g; g.x=(unsigned int)((Nw+b.x-1)/b.x); g.y=1; g.z=1;
   wsetones_k<<<g,b>>>(wones,Nw);}
  return;
}// END SETTER.........................................................../









// DESTROY NONLINEAR...................................................../
void NonDestroy(void){   cudaFree(aux1);      cudaFree(aux2);
    cudaFree(u_p.x);     cudaFree(u_p.y);     cudaFree(u_p.z);
    cudaFree(d1u_p.x);   cudaFree(d1u_p.y);   cudaFree(d1u_p.z);
    cudaFree(d2u_p.x);   cudaFree(d2u_p.y);   cudaFree(d2u_p.z); 
    cudaFree(d3u_p.x);   cudaFree(d3u_p.y);   cudaFree(d3u_p.z);   cudaFree(jrowb);
    cudaFree(dc_p.x);    cudaFree(dc_p.y);    cudaFree(dc_p.z);
    cudaFree(c_p);       cudaFree(aux3);      cudaFree(y);
    cudaFree(BC_p);      cudaFree(auxBC);     cudaFree(c_pln);
    cudaFree(wint);      cudaFree(wintw);    cudaFree(wband);    cudaFree(wones);
    cudaFree(wexL);      cudaFree(wexG);     cudaFree(cmaxd);    cudaFree(cmind);
    cudaFree(wbandB);    cudaFree(wbandT);
#if V2E_GBE && V2E_MODE==0
    cudaFree(g_gres);
#endif
    cudaFree(k0rc); return;
}// END NONLINEAR DESTROYER............................................../







// PAD FORWARD.........................................................../
void padForward(float2 *pad,float2 *u){
    // Dimension
    dim3 grid,block; block.x=block_size; 
    grid.x = (NY*NXP*NZP + block.x - 1)/block.x;
    // Call kernel
    padForward_k<<<grid,block>>>(pad,u); return;
}// END PAD FORWARD....................................................../

// PAD BACKWARD........................................................../
void padBackward(float2 *u,float2 *pad){
    // Dimension
    dim3 grid,block; block.x=block_size;
    grid.x = (NY*NXP*NZP + block.x - 1)/block.x;
    // Call kernel
    padBackward_k<<<grid,block>>>(u,pad); return;
}// END PAD BACKWARD...................................................../

// PAD BACKWARD BC......................................................./
void padBackwardBC(float2 *u,float2 *pad){
    // Dimension
    dim3 grid,block; block.x=block_size;
    grid.x = (4*NXP*NZP + block.x - 1)/block.x;
    // Call kernel
    padBackward_BC_k<<<grid,block>>>(u,pad); return;
}// END PAD BACKWARD BC................................................../









// INIT CH FIELD.........................................................../
void initCh(float2 *ch, double *y_h,float th_s){
   // Read .bin files Careful they must have the same length u input
   if(restart>0){ printf("Reading initial condition of ch\n");
    rBufferBinary((float*)ch,"ch_s.bin",sizeof(float2),NY*NX*NZ);}
   // Usually u initialize with -1 in the wholde domain
   else{ printf("Preparing initial condition\n");
   // Auxiliary variables
   double *y; 
   // Copy to device
   CHECK_CUDART(cudaMalloc(&y ,NY*sizeof(double)));
   CHECK_CUDART(cudaMemcpy(y,y_h,NY*sizeof(double),cudaMemcpyHostToDevice));
   // Grid dimension
   dim3 block,grid; block.x=block_size;
   grid.x=(2*NXP*NZP+block.x-1)/block.x; grid.y=NY;
   // Call kernel
   add_drop_k<<<grid,block>>>((float*)c_p,y,th_s);
   // fftForward and pad backward
   fftForward(c_p); padBackward(ch,c_p);  cudaFree(y);
   }// end no restarting
   // Return
   return;
}// END INIT FIELD........................................................./





