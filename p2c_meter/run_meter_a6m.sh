#!/bin/bash
# k=0 budget-meter runs for the a6 static pair (P2(d)). Run ON THE CLUSTER.
# Stage 1 (meter commit only):  a6m_fix (dt2.5e-4, B rows)  + a6m_fd3 (dt5e-5, fd3 fallback)
# Stage 2 (AFTER the NY257/dt5e-5 table row is committed and pulled):
#                               a6m_unc (dt5e-5, B rows) = the unconfound arm
# Usage: ./run_meter_a6m.sh stage1|stage2
set -e
REPO=${REPO:-/home/marca/channelCHNS_YL}
RUNROOT=$REPO/p2c_meter
STAGE=${1:-stage1}

echo "=== meter runs: repo $REPO, built-from $(git -C $REPO rev-parse HEAD), stage $STAGE"
[ -z "$(git -C $REPO status --porcelain)" ] || {
  echo " ERROR: cluster working tree not clean (commit + push + pull first)"; exit 1; }
[ -f $REPO/code/src/mod_meter.cu ] || {
  echo " ERROR: mod_meter.cu missing - the meter commit is not on this tree"; exit 1; }
grep -q "k0_meter_hookA" $REPO/code/src/mod_nonlinear.cu || {
  echo " ERROR: hook A missing in mod_nonlinear.cu"; exit 1; }
grep -q "k0_meter_hookB" $REPO/code/src/mod_integrate.cu || {
  echo " ERROR: hook B missing in mod_integrate.cu"; exit 1; }

build() { # $1=tag  $2=flags
  echo "=== building wnCH_NS_$1 ==="
  ( cd $REPO/code && make clean && make -j4 FLAGS="$2" && cp wnCH_NS $REPO/wnCH_NS_$1 )
}

run() { # $1=tag  $2=rundir  $3=expect  ("fix" = 5-point row ACTIVE, "fd3" = fallback ACTIVE)
  local RUN=$RUNROOT/$2; mkdir -p $RUN
  cat > $RUN/case.in <<EOF
th_s 50.0
Bo 0.0
t_tot 1.0
dt_mp 0.05
dt_rms 0.005
dt_pln 0.5
dt_bin 50.0
outdir ./
EOF
  echo "=== running $1 in $RUN ==="
  ( cd $RUN && $REPO/wnCH_NS_$1 case.in > run.log 2>&1 )
  for f in diag_k0.txt diag_v_int.txt ycg.txt run_info.txt; do
    [ -s $RUN/$f ] || { echo " ERROR: $2 produced no $f"; exit 1; }
  done
  if [ "$3" = "fix" ]; then
    grep -q "WARNING: no conservation-consistent" $RUN/run.log && {
      echo " FAIL: $2 ran the FALLBACK - arm invalid (expected the 5-point row)"; exit 1; }
    grep -q "5-POINT conservation-consistent (fix ACTIVE)" $RUN/diag_k0.txt || {
      echo " FAIL: $2 diag_k0 header does not say fix ACTIVE"; exit 1; }
  else
    grep -q "WARNING: no conservation-consistent" $RUN/run.log || {
      echo " FAIL: $2 did NOT run the fallback (expected fd3 for this arm)"; exit 1; }
    grep -q "3-POINT FALLBACK (fix INACTIVE)" $RUN/diag_k0.txt || {
      echo " FAIL: $2 diag_k0 header does not say fix INACTIVE"; exit 1; }
  fi
  echo "=== done $1: $(grep -vc '^#' $RUN/diag_k0.txt) k0 rows, $(grep -vc '^#' $RUN/diag_v_int.txt) diag rows ==="
}

F6="-DNY=257 -DNX=256 -DNZ=129 -DCn=0.025 -DLX=5.0 -DLY=5.0 -DLZ=5.0 -DRe=50 -Drho_r=1.0"

if [ "$STAGE" = "stage1" ]; then
  # fd3 arm MUST be built BEFORE the dt5e-5 table row exists, so that it
  # genuinely runs the 3-point fallback (this reproduces the a6_static_fd3
  # configuration). The runner refuses to run stage1 if the row is present.
  if grep -q "NY==257 && Cn==0.025 && dt==5.0e-5" $REPO/code/src/mod_compFD.cu; then
    echo " ERROR: the NY257/dt5e-5 table row is already in mod_compFD.cu."
    echo " Stage 1 must run without it (the fd3 arm needs the fallback)."
    echo " If stage 1 already ran, go to stage 2."; exit 1;
  fi
  build a6mfix "$F6 -Ddt=2.5e-4"
  run  a6mfix a6m_fix fix
  build a6mfd3 "$F6 -Ddt=5.0e-5"
  run  a6mfd3 a6m_fd3 fd3
elif [ "$STAGE" = "stage2" ]; then
  grep -q "NY==257 && Cn==0.025 && dt==5.0e-5" $REPO/code/src/mod_compFD.cu || {
    echo " ERROR: NY257/dt5e-5 table row missing (see METER.md precondition; commit row_NY257_dt5e-5.c)"; exit 1; }
  build a6munc "$F6 -Ddt=5.0e-5"
  run  a6munc a6m_unc fix
else
  echo " ERROR: unknown stage '$STAGE' (use stage1|stage2)"; exit 1
fi
echo "=== METER_STAGE_DONE: sync $RUNROOT back (case.in run.log run_info.txt ycg.txt diag_v_int.txt diag_k0.txt pln_*.bin) ==="
