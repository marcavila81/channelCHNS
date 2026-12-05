#!/bin/bash
# Signed-diag regression pilot: build with the a6m_fix2 flags, run 300 steps
# (t_tot=0.075) into p2c_meter/sdiag_pilot, then bitwise-compare the first 300
# steps against the existing p2c_meter/a6m_fix2 control. Run ON THE CLUSTER.
set -e
REPO=${REPO:-/home/marca/channelCHNS_YL}
RUNROOT=$REPO/p2c_meter
CTRL=$RUNROOT/a6m_fix2
NEW=$RUNROOT/sdiag_pilot

echo "=== signed-diag regression: repo $REPO, HEAD=$(git -C $REPO rev-parse HEAD)"
grep -q "wones" $REPO/code/src/mod_nonlinear.cu || { echo " ERROR: wones missing - patch not synced"; exit 1; }
grep -q "SdotE_signed" $REPO/code/src/mod_nonlinear.cu || { echo " ERROR: Sdot calls missing"; exit 1; }
[ -d "$CTRL" ] || { echo " ERROR: control $CTRL missing"; exit 1; }

echo "=== building wnCH_NS_sdiag ==="
( cd $REPO/code && make clean && make -j4 \
    FLAGS="-DNY=257 -DNX=256 -DNZ=129 -DCn=0.025 -DLX=5.0 -DLY=5.0 -DLZ=5.0 -DRe=50 -Drho_r=1.0 -Ddt=2.5e-4" \
    && cp wnCH_NS $REPO/wnCH_NS_sdiag ) || { echo " ERROR: build failed"; exit 1; }

mkdir -p $NEW
cat > $NEW/case.in <<EOF
th_s 50.0
Bo 0.0
t_tot 0.075
dt_mp 0.05
dt_rms 0.005
dt_pln 0.5
dt_bin 50.0
outdir ./
EOF
echo "=== running sdiag_pilot (t_tot=0.075, 300 steps) in $NEW ==="
( cd $NEW && $REPO/wnCH_NS_sdiag case.in > run.log 2>&1 )
for f in diag_v_int.txt diag_k0.txt ycg.txt run_info.txt pln_0.00.bin; do
  [ -s $NEW/$f ] || { echo " ERROR: sdiag_pilot produced no $f"; exit 1; }
done

echo "=== bitwise comparisons vs $CTRL (first 300 steps / t<=0.075) ==="
python3 - "$CTRL" "$NEW" <<'PYEOF'
import sys
ctrl, new = sys.argv[1], sys.argv[2]
ok = True
def rows(p, skip_hash=True):
    return [l for l in open(p) if not (skip_hash and l.startswith('#')) and l.strip()]
# diag_v_int: cols 1-8 exact for t<=0.075; cols 9-12 present, finite; M_int_w_s <= M_int_w
c = [l.split() for l in rows(f'{ctrl}/diag_v_int.txt') if float(l.split()[0]) <= 0.075 + 1e-12]
n = [l.split() for l in rows(f'{new}/diag_v_int.txt') if float(l.split()[0]) <= 0.075 + 1e-12]
assert len(c) == len(n) and len(n) > 0, f"row count mismatch {len(c)} vs {len(n)}"
bad = sum(1 for a, b in zip(c, n) if a[:8] != b[:8])
print(f"diag_v_int rows t<=0.075: {len(n)}; cols1-8 mismatches: {bad} -> {'PASS' if bad==0 else 'FAIL'}")
ok &= bad == 0
nf = sum(1 for b in n if len(b) != 12 or any(x in ('nan','inf','-inf') for x in b[8:12]))
mw = sum(1 for b in n if float(b[8]) > float(b[6]) + 0.0)
print(f"diag_v_int cols9-12 present&finite: {'PASS' if nf==0 else 'FAIL'}; M_int_w_s<=M_int_w violations: {mw} -> {'PASS' if mw==0 else 'FAIL'}")
ok &= nf == 0 and mw == 0
# diag_k0: first 300 data rows exact
ck = rows(f'{ctrl}/diag_k0.txt')[:300]
nk = rows(f'{new}/diag_k0.txt')[:300]
same = ck == nk
print(f"diag_k0 first 300 rows identical: {'PASS' if same else 'FAIL'} ({len(ck)} vs {len(nk)} rows)")
ok &= same and len(nk) == 300
# ycg: rows t<=0.075 exact
cy = [l for l in rows(f'{ctrl}/ycg.txt') if float(l.split()[0]) <= 0.075 + 1e-12]
ny = [l for l in rows(f'{new}/ycg.txt') if float(l.split()[0]) <= 0.075 + 1e-12]
same = cy == ny
print(f"ycg rows t<=0.075 identical: {'PASS' if same else 'FAIL'} ({len(cy)} vs {len(ny)} rows)")
ok &= same
print("REGRESSION VERDICT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PYEOF
echo "=== md5 pln_0.00.bin: ctrl=$(md5sum $CTRL/pln_0.00.bin | cut -d' ' -f1) new=$(md5sum $NEW/pln_0.00.bin | cut -d' ' -f1)"
cmp -s $CTRL/pln_0.00.bin $NEW/pln_0.00.bin && echo "pln_0.00.bin: PASS (identical)" || { echo "pln_0.00.bin: FAIL"; exit 1; }
echo "=== SDIAG_REGRESSION_DONE ==="
