/* NY257 / Cn0.025 / dt5.0e-5 conservation-consistent 5-point wall rows
   (variant B, same multi-start construction as the other table rows;
   deterministic solve, seed 5, 4 starts; cost 1.6e-14, max|eig(A)|=1.000000,
   moments x2 -1.4e-11 x4 +4.8e-11 x6 +1.2e-9, blob first-step drift +6.3e-12
   vs fd3 +1.9e-6; exact derivative row on {1,y}; full double precision
   required - rounding-sensitive coefficients).
   Purpose: the a6 static-pair UNCONFOUND arm (same case as a6_static_fd3,
   dt=5e-5, but with the conservation-consistent rows instead of the fd3
   fallback) - separates dt from wall rows.
   Commit as a second, separate commit AFTER the meter commit and AFTER
   stage 1 has run (run_meter_a6m.sh stage1 refuses to run once this row is
   in the tree, so the fd3 arm stays genuinely fd3).  */
// Paste this block verbatim into the if-chain in code/src/mod_compFD.cu
// (any position; the conditions are disjoint):
#if 0
 } else if(NY==257 && Cn==0.025 && dt==5.0e-5){ // a6 static-pair unconfound arm
    FD_h[0]=-4274.985189762031;  FD_h[1]= 2900.609245208149;
    FD_h[2]= 2186.4512192555158; FD_h[3]= -951.2705685479278;
    FD_h[4]=   139.19529384629553;
    FD_h[5]=  -139.19529384629553; FD_h[6]= 951.2705685479278;
    FD_h[7]= -2186.4512192555158; FD_h[8]=-2900.609245208149;
    FD_h[9]=  4274.985189762031; fd5=1;
  }
#endif
