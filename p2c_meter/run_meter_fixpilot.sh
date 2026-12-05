#!/bin/bash
# P2(d) Phase A fix pilot: k=0 rhs assembled in f64 and fed to the th solve.
# Two arms, no staging. Run ON THE CLUSTER.
#   a6m_fix2: dt=2.5e-4 (table row active)
#   a6m_unc2: dt=5.0e-5 (table row active)
# Pre-patch controls (a6m_fix, a6m_fd3, a6m_unc) are NOT rerun here.
set -e
REPO=${REPO:-/home/marca/channelCHNS_YL}
RUNROOT=$REPO/p2c_meter

echo "=== fix pilot: repo $REPO, built-from $(git -C $REPO rev-parse HEAD)"
[ -z "$(git -C $REPO status --porcelain)" ] || {
  echo " ERROR: cluster working tree not clean (commit + push + pull first)"; exit 1; }
grep -q "wk0rhs_k" $REPO/code/src/mod_linear.cu || {
  echo " ERROR: wk0rhs_k missing - the Phase A patch is not on this tree"; exit 1; }

build() { # $1=tag  $2=flags
  echo "=== building wnCH_NS_$1 ==="
  ( cd $REPO/code && make clean && make -j4 FLAGS="$2" && cp wnCH_NS $REPO/wnCH_NS_$1 ) \
    || { echo " ERROR: build of $1 failed"; exit 1; }
}

run() { # $1=tag  $2=rundir  $3=expected k0 rows (approx)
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
  # both dt values have table rows on main: the fallback warning must be ABSENT
  if grep -q "WARNING: no conservation-consistent" $RUN/run.log; then
    echo " FAIL: $2 ran the FALLBACK - arm invalid (expected the 5-point row)"; exit 1;
  fi
  grep -q "5-POINT conservation-consistent (fix ACTIVE)" $RUN/diag_k0.txt || {
    echo " FAIL: $2 diag_k0 header does not say fix ACTIVE"; exit 1; }
  grep -q "phaseA: k=0 rhs assembled in f64" $RUN/diag_k0.txt || {
    echo " FAIL: $2 diag_k0 header missing the phaseA line"; exit 1; }
  # 17 columns, expected row count ballpark
  local ncol=$(awk '!/^#/{print NF; exit}' $RUN/diag_k0.txt)
  [ "$ncol" = "17" ] || { echo " FAIL: $2 diag_k0.txt has $ncol columns (expected 17)"; exit 1; }
  local nrow=$(grep -vc '^#' $RUN/diag_k0.txt)
  echo "=== done $1: $nrow k0 rows, $(grep -vc '^#' $RUN/diag_v_int.txt) diag rows (expected ~$3) ==="
}

F6="-DNY=257 -DNX=256 -DNZ=129 -DCn=0.025 -DLX=5.0 -DLY=5.0 -DLZ=5.0 -DRe=50 -Drho_r=1.0"

build a6mfix2 "$F6 -Ddt=2.5e-4"
run  a6mfix2 a6m_fix2 4001
build a6munc2 "$F6 -Ddt=5.0e-5"
run  a6munc2 a6m_unc2 19998
echo "=== FIXPILOT_DONE: sync $RUNROOT/{a6m_fix2,a6m_unc2} back (case.in run.log run_info.txt ycg.txt diag_v_int.txt diag_k0.txt pln_*.bin) ==="
