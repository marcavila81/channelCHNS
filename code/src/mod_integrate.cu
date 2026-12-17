#include"head.h"
#if V1P2_PDIAG
static void pdiag_dump(float2 *ch, vfield u, int step, float tt);
#endif
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- SUBROUTINES to calculate functions to integrate
// AUTHOR: ----------- Daniel Morón Montesdeoca
// DATE:   ----------- 01/08/2024
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
/* Runtime run/output parameters, set from the input file in main.cu -------*/
float t_tot, dt_mp, dt_rms, dt_pln, dt_bin;
float ycg_stop=0.0f, ycg_last=0.0f;   // optional ycg stop (0 = disabled)
/*++++++++++++++++++++++++++++++ KERNELS +++++++++++++++++++++++++++++++++*/


/*+++++++++++++++++++++++++++ INTERNAL FUNCTIONS +++++++++++++++++++++++++*/
static void main_int(float2 *p,float2 *g,float2 *ch,vfield u,float2 *ux,
                     vfield rhs,float2 *rhc,float2 *rux,float2 *th_BC,     
     		    float2 *thn_BC,float2 *ch_BC,float2 *chn_BC,float2 *th);
/*+++++++++++++++++++++++++++ MAIN FUNCTION ++++++++++++++++++++++++++++++*/
// MAIN FUNCTION TO INTEGRATE............................................../
void integrate(vfield u,float2 *ch,float Bo,float We,float th_s){
  // Allocate variables
  float2 *th,*hp,*hg,*hc,*p,*g,*ux,*rhc,*rux,*hux;
  float2 *th_BC,*ch_BC,*thn_BC,*chn_BC;
  // Allocate data of the integration
  size_t size_p=NY*NX*NZ*sizeof(float2);  vfield rhs,ub;
  CHECK_CUDART(cudaMalloc(&rhc,size_p));
  CHECK_CUDART(cudaMalloc(&ub.x,size_p));
  CHECK_CUDART(cudaMalloc(&ub.y,size_p));
  CHECK_CUDART(cudaMalloc(&ub.z,size_p));
  CHECK_CUDART(cudaMalloc(&rhs.x,size_p));
  CHECK_CUDART(cudaMalloc(&rhs.y,size_p));
  CHECK_CUDART(cudaMalloc(&rhs.z,size_p));
  CHECK_CUDART(cudaMalloc(&g,size_p)); 
  CHECK_CUDART(cudaMalloc(&p,size_p)); 
  CHECK_CUDART(cudaMalloc(&hc,size_p));
  CHECK_CUDART(cudaMalloc(&hp,size_p)); 
  CHECK_CUDART(cudaMalloc(&hg,size_p));
  CHECK_CUDART(cudaMalloc(&th,size_p));
  // For BC of the CH equation
  size_p=2*NX*NZ*sizeof(float2); 
  CHECK_CUDART(cudaMalloc(&th_BC,size_p));
  CHECK_CUDART(cudaMalloc(&ch_BC,size_p));
  CHECK_CUDART(cudaMalloc(&thn_BC,size_p));
  CHECK_CUDART(cudaMalloc(&chn_BC,size_p));
  // For mean profile
  size_p=NY*sizeof(float2);
  CHECK_CUDART(cudaMalloc(&ux,size_p));
  CHECK_CUDART(cudaMalloc(&rux,size_p));
  CHECK_CUDART(cudaMalloc(&hux,size_p)); 
  // STEP 0  : INITIALIZATION - - - - - - - - - - - - - - - - - - - - -
  float *flag = (float *)malloc(3*sizeof(float)); 
  flag[0]=float(dt);flag[1]=float(dt);flag[2]=float(dt);char file[512];
  float t=0.0,t_mp=0.0,t_rms=0.0,t_bin=0.0,t_pln=0.0;
  // Step 0.1: Initial phi, g and old u
  v_to_phi(p,u.y);  u_to_g(g,u.x,u.z);  copyVfield(ub,u);
  // Step 0.2: Compute the initial hp(rhs.x) hg(rhs.z)
  init_nonlinear(rhs,rhc,rux,u,ch,ux,flag,th_BC,ch_BC,ub,Bo,We,th_s);     
  // Step 0.3: Copy to the previous to last rhs/BC
  copyBuffer(hp,rhs.x);       copyBuffer(hg,rhs.z);  
  copyBuffer(hc,rhc);         copyBufferux(hux,rux);
  copyBufferBC(thn_BC,th_BC); copyBufferBC(chn_BC,ch_BC); 
  flag[0]=0.0;  flag[1]=0.0;  flag[2]=0.0;
  // STEP 1  : LOOP ON TIME STEPS- - - - - - - - - - - - - - - - - - -
  while(t<=t_tot){
    // STEP 1.0.1: If needed prepare the output to mean profile file
    if(t_mp/dt_mp>=1){flag[0]=t;t_mp=0.0;printf("\n Time = %.3f\n",t);}
    // STEP 1.0.2: If needed prepare the output to rms profile file
    if(t_rms/dt_rms>=1){flag[1]=t;t_rms=0.0;}
    // STEP 1.0.3: If needed prepare the output to plot the plane
    if(t_pln/dt_pln>=1){flag[2]=t;t_pln=0.0;}
    // STEP 1.1: Compute the rhs save to u! (inside u also update ub)
#if V1P2_PDIAG
    g_v1p2_t=t;
#endif
    nonlinear(u,ch,ux,rhs,rhc,rux,p,g,hp,hg,hc,hux,flag,th_BC,ch_BC,ub,Bo,We,th_s);
    // STEP 1.2: Wrapper for the integration
    main_int(p,g,ch,u,ux,rhs,rhc,rux,th_BC,thn_BC,ch_BC,chn_BC,th);
#if V2E_ENERGY
    v2e_meter(ch, th, t+dt);
#endif
#if V1P2_PDIAG
    if(g_v1p2_step<=12){ pdiag_dump(ch,u,g_v1p2_step,t+dt); }
    g_v1p2_step++;
#endif 
    // STEP 1.3: new time step
    t+=dt; t_mp+=dt; t_rms+=dt; t_bin+=dt; t_pln+=dt;
    flag[0]=0.0; flag[1]=0.0;  flag[2]=0.0;
    // STEP 1.3b: optional ycg stop (non-solver loop control, case3 detachment):
    // stop once the drop centroid reaches ycg_stop; the outro below flushes outputs
    if(ycg_stop>0.0f && ycg_last>=ycg_stop){
      printf("\n YCG STOP: ycg=%.6f >= ycg_stop=%.6f at t=%.6f -- stopping run\n",
             (double)ycg_last,(double)ycg_stop,(double)t);
      break;
    }
    // Write to binary files
    if(t_bin/dt_bin>=1){t_bin=0.0;
      sprintf(file,"%sch_%02.2f.bin",OUT,t);
      wBufferBinary((float*)ch, file,sizeof(float2),NY*NX*NZ);
    }// end write to binary files
  }// end loop on time steps _ - _ - _ - _ - _ - _ - _ - _ - _ - _ - _
  // OUTRO : - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
 sprintf(file,"%sch_%02.2f.bin",OUT,t);
 wBufferBinary((float*)ch, file,sizeof(float2),NY*NX*NZ);
 cudaFree(rhs.x); cudaFree(rhs.y); cudaFree(rhs.z); free(flag); 
 cudaFree(g);     cudaFree(p);     cudaFree(hp);    cudaFree(hg); 
 cudaFree(ux);    cudaFree(rux);   cudaFree(hux);   cudaFree(th); 
 cudaFree(rhc);   cudaFree(hc);    cudaFree(th_BC); cudaFree(thn_BC);
 cudaFree(ub.x);  cudaFree(ub.y);  cudaFree(ub.z);
 cudaFree(ch_BC); cudaFree(chn_BC);        return;
}// END MAIN FUNCTION TO INTEGRATE........................................./




#if V1P2_PDIAG
int g_v1p2_step=0; float g_v1p2_t=0.0f;
// PER-IX SPECTRAL NORMS of c and |u|^2 (packed spectral, sum over kz per ix)...../
static void pdiag_dump(float2 *ch, vfield u, int step, float tt){
  static float2 *hbuf=0,*hpbuf=0,*dscr=0;
  size_t psz=(size_t)NY*NX*NZ, dsz=(size_t)NY*NXP*NZP;
  if(!hbuf){ hbuf=(float2*)malloc(psz*sizeof(float2)); hpbuf=(float2*)malloc(dsz*sizeof(float2));
             CHECK_CUDART(cudaMalloc(&dscr,dsz*sizeof(float2))); }
  char fn[600]; sprintf(fn,"%spdiag_spec.txt",OUT); FILE *f=fopen(fn,"a");
  fprintf(f,"# step %d t %.6g\n",step,tt);
  double *sc=(double*)calloc(NX,sizeof(double));  double *su=(double*)calloc(NX,sizeof(double));
  double *scd=(double*)calloc(NXP,sizeof(double)); double *sud=(double*)calloc(NXP,sizeof(double));
  CHECK_CUDART(cudaMemcpy(hbuf,ch,psz*sizeof(float2),cudaMemcpyDeviceToHost));
  for(size_t i=0;i<NY;i++) for(int ix=0;ix<NX;ix++){ size_t b=(size_t)i*NX*NZ+(size_t)ix*NZ;
    for(int iz=0;iz<NZ;iz++){ float2 v=hbuf[b+iz]; sc[ix]+=(double)v.x*v.x+(double)v.y*v.y; } }
  float2 *comps[3]={u.x,u.y,u.z};
  for(int c=0;c<3;c++){ CHECK_CUDART(cudaMemcpy(hbuf,comps[c],psz*sizeof(float2),cudaMemcpyDeviceToHost));
    for(size_t i=0;i<NY;i++) for(int ix=0;ix<NX;ix++){ size_t b=(size_t)i*NX*NZ+(size_t)ix*NZ;
      for(int iz=0;iz<NZ;iz++){ float2 v=hbuf[b+iz]; su[ix]+=(double)v.x*v.x+(double)v.y*v.y; } } }
  for(int ix=0;ix<NX;ix++) fprintf(f,"P %d %.10g %.10g\n",ix,sc[ix],su[ix]);
  // padded (dealias) view: padForward packed->padded, per-ix over NXP
  padForward(dscr,ch); CHECK_CUDART(cudaMemcpy(hpbuf,dscr,dsz*sizeof(float2),cudaMemcpyDeviceToHost));
  for(size_t i=0;i<NY;i++) for(int ix=0;ix<NXP;ix++){ size_t b=(size_t)i*NXP*NZP+(size_t)ix*NZP;
    for(int iz=0;iz<NZP;iz++){ float2 v=hpbuf[b+iz]; scd[ix]+=(double)v.x*v.x+(double)v.y*v.y; } }
  for(int c=0;c<3;c++){ padForward(dscr,comps[c]); CHECK_CUDART(cudaMemcpy(hpbuf,dscr,dsz*sizeof(float2),cudaMemcpyDeviceToHost));
    for(size_t i=0;i<NY;i++) for(int ix=0;ix<NXP;ix++){ size_t b=(size_t)i*NXP*NZP+(size_t)ix*NZP;
      for(int iz=0;iz<NZP;iz++){ float2 v=hpbuf[b+iz]; sud[ix]+=(double)v.x*v.x+(double)v.y*v.y; } } }
  for(int ix=0;ix<NXP;ix++) fprintf(f,"D %d %.10g %.10g\n",ix,scd[ix],sud[ix]);
  fclose(f); free(sc); free(su); free(scd); free(sud); return;
}
#endif

/*+++++++++++++++++++++ WRAPPER OF INTEGRATION FUNCTION ++++++++++++++++++*/
// FUNCTION TO PERFORM THE INTEGRATION...................................../
static void main_int(float2 *p,float2 *g,float2 *ch,vfield u,float2 *ux,
                     vfield rhs,float2 *rhc,float2 *rux,float2 *th_BC,
	float2 *thn_BC,float2 *ch_BC,float2 *chn_BC,float2 *th){
 // STEP 0: INITIALIZATION
 double2 bco,bc2; bco.x=0.0; bco.y=0.0; bc2.x=0.0; bc2.y=0.0;
 // STEP 1: SOLVE FOR THE EQUATION OF G
 LU_pg(g,u.z,bco,bc2); 
 // STEP 2: SOLVE FOR THE EQUATION OF P
 LU_pg(p,u.x,bco,bc2); 
 // STEP 3: SOLVE FOR THE EQUATION OF V
 LU_v(u.y,p,bco,bc2); 
 // STEP 4: CORRECT THE BOUNDARY CONDITION. AND MODE ZZ
 corr_bcon(p,u.y);  vg_to_u(u.x,u.z,g,u.y);  main_ZZ(u,p,g);
 // STEP 5: INTEGRATE THE EQUATION OF THE MEAN PROFILE save to rux/adj flux
 // bco.x=0.0; bc2.x=0.0; LU_x(ux,rux,bco,bc2);          
 // STEP 6: WRITE THE MEAN PROFILE TO U.X
 // dim3 block,grid; block.x=block_size;
 // block.x=block_size; grid.x=(NY+block.x-1)/block.x; grid.y=1;  
 // copyuxb_k<<<grid,block>>>(u.x,ux);  
// STEP 7: SOLVE FOR THE AUXILIARY TH VARIABLE
#if V2E_MODE==1
// SAVS: two affine solves of the s_bar CH operator: c1 from the g=f'-s_bar*c
// rhs (homogeneous BCs, its OWN k=0 f64 assembly k0rc1 via LU_th_v2e), then
// c0 from the advection rhs (real BCs); the last LU_th call leaves the
// correct k=0 assembly in k0rc for the k=0 meter
LU_th_v2e(g_v2e_th1, g_v2e_rhs1, v2e_zbcT(), v2e_zbcT(), g_v2e_k0rc1);
LU_ch(g_v2e_c1b, g_v2e_th1, v2e_zbcC(), v2e_zbcC());
LU_th(th,rhc,th_BC,thn_BC);
// STEP 8: SOLVE FOR THE CH VARIABLE
LU_ch(g_v2e_c0b, th,ch_BC,chn_BC);
v2e_combine_eta(ch, g_v2e_c0b, g_v2e_c1b);   // ch = c0 + eta*c1, r update
#else
LU_th(th,rhc,th_BC,thn_BC);
// STEP 8: SOLVE FOR THE CH VARIABLE
LU_ch(ch, th,ch_BC,chn_BC);
#endif
 // k=0 budget meter (measurement only, mod_meter.cu): gather the solves and
 // the previous-step BCs, log one diag_k0.txt row for this step
 k0_meter_hookB(th,ch,th_BC,thn_BC,ch_BC,chn_BC);
 // STEP 9: SAVE THE BCon FOR THE NEXT STEP
 copyBufferBC(thn_BC,th_BC); copyBufferBC(chn_BC,ch_BC); return;
}// END FUNCTION TO PERFORM THE INTEGRATION................................/

