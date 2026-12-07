#include"head.h"
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
// PURPOSE:----------- SUBROUTINES to perform input/output operations
// AUTHOR: ----------- Daniel Morón Montesdeoca
// DATE:   ----------- 28/12/2023
/*++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++*/
/*+++++++++++++++++++++++++++++++ KERNELS ++++++++++++++++++++++++++++++++*/
// KERNEL FOR MEAN PROFILE INITIALIZATION................................../
static __global__ void initux_k(float2 *ux,double *y){
  // Index & Stopper
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=NY){return;} int h=i*NX*NZ;
  // Set Values
  ux[h].x=0.0;     ux[h].y=0.0;
}// KERNEL FOR MEAN PROFILE INITIALIZATION................................./


// KERNEL TO WRITE TO VEC_MP.............................................../
static __global__ void wrt_mp_k(float *vec_mp,float2 *ux,float flag,
		                                               int cnt_mp){
 // Index of kernel
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  // Stopper & index 
  if(k>NY){return;} int i=cnt_mp*(NY+1)+k;
  // Time thread
  if(k<1){vec_mp[i]=flag;   return;}
  // Other threads
  else{vec_mp[i]=ux[k-1].x; return;}
}// END KERNEL TO WRITE TO VEC_MP........................................../

// KERNEL TO WRITE TO VEC_RMS............................................../
static __global__ void wrt_rms_k(float *vc,float2 *u,float t,int cnt,int h){
  // Index of kernel
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  // Stopper & index in the vector;                index in the velocity
  if(k>NY){return;} int i=cnt*3*(NY+1)+h*(NY+1)+k, j=(k-1)*NXP*NZP;
  // Time thread
  if(k<1){vc[i]=t;} else{vc[i]=u[j].x;}
}// END KERNEL TO WRITE TO VEC_RMS........................................./


/*+++++++++++++++++++++++++++ INTERNAL FUNCTIONS +++++++++++++++++++++++++*/
// Variables for all files
static double *y;           FILE *ptr_mp,*ptr_rms;
static float *vec_mp;      static int cnt_mp;
static float *vec_rms;     static int cnt_rms;


/*+++++++++++++++++++++++++++++ MAIN FUNCTIONS +++++++++++++++++++++++++++*/
// SETTER OF IN OUT VARIABLES............................................../
void setIO(double *y_h){
  // Allocate y
  CHECK_CUDART(cudaMalloc(&y ,NY*sizeof(double)));
  CHECK_CUDART(cudaMemcpy(y,y_h,NY*sizeof(double),cudaMemcpyHostToDevice));
  return;
  // Open file of the Mean Profile·············
  ptr_mp = fopen("./io_mp.txt","w");
  // Write the first time step
  fprintf(ptr_mp,"%.8e  ",0.0); cnt_mp=0;
  // Write the y grid in the two files
  for(int i=0;i<NY;i++){fprintf(ptr_mp,"%.8e  ",y_h[i]);}
  fprintf(ptr_mp,"\n");
  // Allocate the vectors to save the intermediate steps of Nu and Re
  size_t size=(NY+1)*dc_mp*sizeof(float);
  CHECK_CUDART(cudaMalloc(&vec_mp,size));
  // Open file of the rms······················
  ptr_rms = fopen("./io_rms.txt","w");
  // Write the first time step
  fprintf(ptr_rms,"%.8e  ",0.0); cnt_rms=0;
  // Write the y grid in the two files
  for(int i=0;i<NY;i++){fprintf(ptr_rms,"%.8e  ",y_h[i]);}
  fprintf(ptr_rms,"\n");
  // Allocate the vectors to save the intermediate steps of Nu and Re
  size=3*(NY+1)*dc_rms*sizeof(float); 
  CHECK_CUDART(cudaMalloc(&vec_rms,size));        return;
}// END SETTER OF IN OUT VARIABLES........................................./



// DESTROY IN OUT........................................................../
void IODestroy(void){cudaFree(y); return; cudaFree(vec_mp); fclose(ptr_mp); 
                                  cudaFree(vec_rms);fclose(ptr_rms); return;
}// END DESTROYER IN OUT.................................................../




/*+++++++++++++++++++++++++++ INITIAL FIELD ++++++++++++++++++++++++++++++*/
// INIT FIELD............................................................../
void initField(vfield u){
   // Read .bin files Careful they must have the same length u input
   if(restart>0){ printf("Reading initial condition\n");
    rBufferBinary((float*)u.x,"ux_s.bin",sizeof(float2),NY*NX*NZ);
    rBufferBinary((float*)u.y,"uy_s.bin",sizeof(float2),NY*NX*NZ);
    rBufferBinary((float*)u.z,"uz_s.bin",sizeof(float2),NY*NX*NZ);}
   // Usually u initialize with the optimum perturbation
   else{ printf("Preparing initial condition\n");
   // Auxiliary variables
    float2 uni; uni.x=0.0; uni.y=0.0;
   // Set current velocity to 0
    uniformVec(u.x,uni); uniformVec(u.y,uni); uniformVec(u.z,uni); 
   // Call function to initialize the Temperature field
   dim3 block,grid; block.x=block_size; grid.x=(NY+block.x-1)/block.x;
   // Kernel
   initux_k<<<grid,block>>>(u.x,y);
   // Add perturbation and noise
   add_pert(u,y);
   }
   // Return
   return;
}// END INIT FIELD........................................................./







/*+++++++++++++++++++++++++++++ WRITE BUFFER +++++++++++++++++++++++++++++*/
// WRITE BUFFER............................................................/
void wBufferBinary(float* w,const char*file,size_t elsize,size_t elements){
    // Allocate memory in host create sizes
    float* t_host=(float*)malloc(elsize*elements); size_t size=elements;
    // Copy w to host
 CHECK_CUDART(cudaMemcpy(t_host,w,elsize*elements, cudaMemcpyDeviceToHost));
    // Open file
    FILE *fp=fopen(file,"wb");
    if(fp==NULL){printf("\nerror escritura: %s",file); exit(1);}
    // Write to file
    size_t fsize =fwrite( (unsigned char*)t_host,elsize,size,fp);
    if(fsize!=size){ printf("\nwriting error: %s",file); exit(1);}
    // Close file and free host
    fclose(fp);    free(t_host); return;
}// END BUFFER WRITER....................................................../


/*++++++++++++++++++++++++++++++ READ BUFFER +++++++++++++++++++++++++++++*/
// READ BUFFER............................................................./
void rBufferBinary(float* w,const char*file,size_t elsize,size_t elements){
    // Allocate memory in host create sizes
    float* t_host=(float*)malloc(elsize*elements); size_t size=elements;
    // Open file
    FILE *fp=fopen(file,"rb");
    if(fp==NULL){printf("\nerror lectura: %s",file); exit(1);}
    // Read file
    size_t fsize =fread( (unsigned char*)t_host,elsize,size,fp);
    if(fsize!=size){ printf("\nreading error: %s",file); exit(1);}
    // Close file
    fclose(fp);
    // Copy to device
  CHECK_CUDART(cudaMemcpy(w,t_host,elsize*elements,cudaMemcpyHostToDevice));
    // Free host and return
    free(t_host); return;
}// END BUFFER READER....................................................../




/*++++++++++++++++++++++++++++++ TO CHECK STUFF ++++++++++++++++++++++++++*/
// WRITE BUFFER H........................................................../
void wBufferBinary_h(float* w,const char* file,int sz){
    FILE *fp=fopen(file,"w");
    // Write to file
    for(int i=0;i<sz;i++){fprintf(fp,"%.8e\n",w[i]);}
    // Close file and free host
    fclose(fp);     return;
}// END BUFFER WRITER H..................................................../


// WRITE MEAN PROFILE TO THE FILE........................................../
void wrt_mp(float2 *ux,float *flag){
  // Read time
  float t=flag[0];
  // Save the current mp and Re1 to the corresponding vectors
  dim3 grid,block;block.x=block_size;grid.x=(NY+block.x)/block.x;grid.y=1;
  wrt_mp_k<<<grid,block>>>(vec_mp,ux,t,cnt_mp);              cnt_mp+=1;
  // If cnt_mp==dc_mp write
  if(cnt_mp==dc_mp){
  // Copy to host
  size_t size=(NY+1)*dc_mp*sizeof(float);float *v_m_h=(float *)malloc(size);
  CHECK_CUDART(cudaMemcpy(v_m_h,vec_mp,size,cudaMemcpyDeviceToHost));
  // Write
  for(int i=0;i<dc_mp;i++){
    for(int j=0;j<NY+1;j++){
      fprintf(ptr_mp,"%.8e  ",v_m_h[i*(NY+1)+j]);
    }// end loop in j
    fprintf(ptr_mp,"\n");  
  }// end loop in i
  // Reset counter
  cnt_mp=0;       free(v_m_h);   
  }return;
}// END WRITE MEAN PROFILE TO THE FILE...................................../


// WRITE RMS TO THE FILE.................................................../
void wrt_rms(vfield d2u,float *flag){
  // Read time
  float t=flag[1];
  // Prepare the kernel
  dim3 grid,block;block.x=block_size;grid.x=(NY+block.x)/block.x;grid.y=1;
  // Write urms
  wrt_rms_k<<<grid,block>>>(vec_rms,(float2 *)d2u.x,t,cnt_rms,0);
  // Write vrms
  wrt_rms_k<<<grid,block>>>(vec_rms,(float2 *)d2u.y,t,cnt_rms,1);
  // Write wrms
  wrt_rms_k<<<grid,block>>>(vec_rms,(float2 *)d2u.z,t,cnt_rms,2);
  // Increase the counter by 1
  cnt_rms+=1;
  // If cnt_rms==dc_rms write to file
  if(cnt_rms==dc_rms){
  // Copy to host
  size_t size=3*(NY+1)*dc_rms*sizeof(float);
  float *v_m_h=(float *)malloc(size);
  CHECK_CUDART(cudaMemcpy(v_m_h,vec_rms,size,cudaMemcpyDeviceToHost));
  // Write
  for(int i=0;i<dc_rms;i++){
   for(int h=0;h<3;h++){
    for(int j=0;j<NY+1;j++){
      fprintf(ptr_rms,"%.8e  ",v_m_h[i*3*(NY+1)+h*(NY+1)+j]);
    }// end loop in j
    fprintf(ptr_rms,"\n");
   }// end loop in h
  }// end loop in i
  // Reset counter
  cnt_rms=0;       free(v_m_h);
  }return;
}// END WRITE RMS TO THE FILE............................................../


// WRITE THE PLANE........................................................./
void wrt_pln(float *c_pln,float *flag,float th_s,float Bo){
 // Name
 char file[512];   float t=flag[2]; 
 sprintf(file,"%spln_%05.2f.bin",OUT,t);   // zero-padded 2-digit integer part: pln_06.00.bin
 // Write
 wBufferBinary((float *)c_pln,file,sizeof(float),NY*NXP); return;
}// END WRITE THE PLANE..................................................../

/*++++++++++++++++++ SPURIOUS-CURRENT DIAGNOSTICS (diag_v_int.txt) ++++++++++*/
// State for wrt_diag: case folder (set once from main) + last reduced values
static char   diag_dir[300]={"\0"};
static float  diag_umax=0.0f, diag_urms=0.0f, diag_I0=0.0f, diag_I0_ref=0.0f, diag_Mplus=0.0f, diag_Mplus_w=0.0f, diag_Mplus_wi=0.0f;
static float diag_I1s=0.0f, diag_I0s=0.0f, diag_Mplus_ws=0.0f, diag_I0s_ref=0.0f;
static float diag_cmax=0.0f, diag_cmin=0.0f, diag_S_liq_ex=0.0f, diag_S_gas_ex=0.0f;
static float diag_Mplus_wb=0.0f, diag_Mplus_wt=0.0f;
void setDiagDir(const char* nme){ snprintf(diag_dir,sizeof(diag_dir),"%s",nme); }
void setDiagVals(float umax,float urms,float I0,float Mplus,float Mplus_w,
                 float Mplus_wi,float I1s,float I0s,float Mplus_ws,
                 float cmax,float cmin,float S_liq_ex,float S_gas_ex,
                 float Mplus_wb,float Mplus_wt){ diag_umax=umax; diag_urms=urms; diag_I0=I0; diag_Mplus=Mplus; diag_Mplus_w=Mplus_w; diag_Mplus_wi=Mplus_wi; diag_I1s=I1s; diag_I0s=I0s; diag_Mplus_ws=Mplus_ws; diag_cmax=cmax; diag_cmin=cmin; diag_S_liq_ex=S_liq_ex; diag_S_gas_ex=S_gas_ex; diag_Mplus_wb=Mplus_wb; diag_Mplus_wt=Mplus_wt; }
// wrt_diag owns ONLY the file write of diag_v_int.txt (append mode, like wrt_ycg).
// Columns (code units): t  umax  u_int_rms  Ifrac  M_int  M_c  M_int_w  M_int_w_int
//                       M_int_w_s  Ifrac_s  I0_s  I1_s  cmax  cmin  S_liq_ex  S_gas_ex
//                       M_int_w_bot  M_int_w_top
//                       (signed _s columns appended; c-saturation columns next;
//                       band-resolved phase volumes last: bottom y<=0.5, interior
//                       0.5<y<LY-0.5 (M_int_w_int above), top y>=LY-0.5)
// Raw code-unit velocities, no rescaling. We = rho_ref U^2 R/sigma with
// rho_ref = liquid = 1 (carrier-reference convention).
// M_int = 0.5*sum(c+1), M_c = sum(c) over the Nphys = NY*NXP*(2*NZP-2)
// physical cells (zero-padded entries contribute 0). M_int/M_c are raw flat
// sums over cells (no y-quadrature weights). M_int_w = 0.5*sum((c+1)*dy_i)
// times dx*dz = physical phase volume in code^3 (trapezoid dy weights, same
// as the V_drop diagnostic in wycg_k); its time trend is the mass
// conservation certificate. M_int_w_int is the same dy-weighted phase volume
// restricted to the interior band 0.5 < y < LY-0.5 (fixed physical band,
// excludes the wall bands with the bottom-wall pump). The Sasum columns are
// absolute-value sums (exact while c >= -1, |c|>1 cells read with flipped
// sign); the _s columns are the signed (algebraic) sums of the same arrays
// via cublasSdot with a ones vector: M_int_w_s, Ifrac_s, I0_s, I1_s.
// M_int_w - M_int_w_s = 2 x (dy-weighted undershoot mass below c=-1, code^3).
// cmax/cmin = global max/min of c over the Nphys physical cells (zero-padded
// entries excluded); S_liq_ex = sum max(c-1,0), S_gas_ex = sum max(-1-c,0)
// over the same cells (raw flat cell sums, no weights) -- c-saturation
// diagnostics for the bulk super-saturation plateau.
void wrt_diag(float *flag,float We){
 char file[512];   float t=flag[1];
 sprintf(file,"%sdiag_v_int.txt",diag_dir);
 if(diag_I0_ref==0.0f && diag_I0>0.0f) diag_I0_ref=diag_I0;   // I0 at first event
 if(diag_I0s_ref==0.0f && diag_I0s>0.0f) diag_I0s_ref=diag_I0s; // signed I0 at first event
 float Ifrac=(diag_I0_ref>0.0f)? diag_I0/diag_I0_ref : 1.0f;
 float Ifrac_s=(diag_I0s_ref>0.0f)? diag_I0s/diag_I0s_ref : 1.0f;
 double Nphys=(double)NY*(double)NXP*(double)(2*NZP-2);
 double M_int=0.5*(double)diag_Mplus;
 double M_c=(double)diag_Mplus-Nphys;
 double M_int_w=0.5*(double)diag_Mplus_w*(double)LX/(double)NXP*(double)LZ/(double)(2*NZP-2);
 double M_int_w_int=0.5*(double)diag_Mplus_wi*(double)LX/(double)NXP*(double)LZ/(double)(2*NZP-2);
 double M_int_w_s=0.5*(double)diag_Mplus_ws*(double)LX/(double)NXP*(double)LZ/(double)(2*NZP-2);
 double M_int_w_bot=0.5*(double)diag_Mplus_wb*(double)LX/(double)NXP*(double)LZ/(double)(2*NZP-2);
 double M_int_w_top=0.5*(double)diag_Mplus_wt*(double)LX/(double)NXP*(double)LZ/(double)(2*NZP-2);
 double I0_s=(double)diag_I0s;   // raw code units, same convention as internal I0
 double I1_s=(double)diag_I1s;   // raw code units, same convention as internal I1
 FILE *ptr=fopen(file,"a");
 fprintf(ptr,"%.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e\n",
         t,diag_umax,diag_urms,Ifrac,M_int,M_c,M_int_w,M_int_w_int,
         M_int_w_s,Ifrac_s,I0_s,I1_s,
         diag_cmax,diag_cmin,(double)diag_S_liq_ex,(double)diag_S_gas_ex,
         M_int_w_bot,M_int_w_top);
 fclose(ptr); return;
}// END WRITE DIAG......................................................../
