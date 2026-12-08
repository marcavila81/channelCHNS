#!/bin/sh
# run_1step_case4.sh -- case-4 IC round-trip rung, CLUSTER version (GPU node).
#
# Runs ONE CN step (t_tot = dt = 5e-4) of the arm-A capwave IC through the
# solver's restart branch, then verifies the round trip with
# check_ch0_case4.py (max abs err gate 5e-4; case-2 calibration 1.3e-4).
#
# Run this ON A GPU NODE (the binary is CUDA); python3 on the node runs the
# checker (pure stdlib).  For an interactive node just invoke the script;
# inside a batch job, call it from the job script.
#
# Usage:
#   ./run_1step_case4.sh <binary> <ic_dir> <workdir> [checker]
#     <binary>   case-4 build of wnCH_NS, compiled with
#                FLAGS="-DNY=257 -DNX=64 -DNZ=5 -DLX=3.0 -DLY=5.0 -DLZ=1.0 \
#                       -DCn=0.025 -Ddt=5e-4 -Drho_r=1.0 -DRe=31.62 -Drestart=1"
#     <ic_dir>    dir containing ch_s.bin ux_s.bin uy_s.bin uz_s.bin
#                (validation/case4_capwave/ic_a0.025 on the Mac)
#     <workdir>   scratch dir for this run (created if absent)
#     [checker]   path to check_ch0_case4.py (default: beside this script)
#
# Exit status: 0 = round trip PASS, nonzero = FAIL or setup error.

set -e

BIN=$1; IC=$2; WD=$3; CHK=${4:-"$(dirname "$0")/check_ch0_case4.py"}
WANT_SHA=${5:-"d05d579ca240b9e4af0ff7cb9f20ac6b82ed998b7e584b21453a13f37bb5dcfc"}
BO=${6:-0.0}

if [ -z "$BIN" ] || [ -z "$IC" ] || [ -z "$WD" ]; then
    echo "usage: $0 <binary> <ic_dir> <workdir> [checker] [expected ch_s sha256] [Bo]" >&2
    exit 2
fi
for f in "$BIN" "$CHK"; do
    if [ ! -e "$f" ]; then echo "ERROR: missing $f" >&2; exit 2; fi
done
for f in ch_s.bin ux_s.bin uy_s.bin uz_s.bin; do
    if [ ! -f "$IC/$f" ]; then echo "ERROR: missing IC file $IC/$f" >&2; exit 2; fi
done

mkdir -p "$WD"
WD=$(cd "$WD" && pwd)
for f in ch_s.bin ux_s.bin uy_s.bin uz_s.bin; do
    cp "$IC/$f" "$WD/"
done

# pin the IC by sha256 (default: pre-registered ic_a0.025 d05d579c...;
# 5th arg overrides for other pinned ICs)
if command -v sha256sum >/dev/null 2>&1; then
    GOT_SHA=$(sha256sum "$WD/ch_s.bin" | awk "{print \$1}")
elif command -v shasum >/dev/null 2>&1; then
    GOT_SHA=$(shasum -a 256 "$WD/ch_s.bin" | awk "{print \$1}")
else
    GOT_SHA="unknown"; echo "WARNING: no sha256 tool found; skipping IC pin" >&2
fi
if [ "$GOT_SHA" != "unknown" ] && [ "$GOT_SHA" != "$WANT_SHA" ]; then
    echo "HARD CHECK FAIL: ch_s.bin sha256 $GOT_SHA != pinned $WANT_SHA" >&2
    exit 2
fi
echo "IC checksum OK: ch_s.bin sha256 $GOT_SHA"

# one CN step (case-2 case.in convention, outdir ./)
# Bo is an optional 6th arg (default 0.0); arms with rho_r<1 need Bo>0
# because the Weber slot We = Bo/(1-rho_r) is singular at Bo=0.
cat > "$WD/case.in" <<EOF
# case4_capwave 1step (IC round-trip rung)
th_s 90.0
Bo $BO
t_tot 0.0005
dt_mp 1.0
dt_rms 1.0
dt_pln 1.0
dt_bin 1.0
outdir ./
EOF

echo "running one CN step in $WD ..."
(cd "$WD" && "$BIN" case.in)

# locate the solver's initial-field dump (outdir ./). Naming changed to
# zero-padded %05.2f (commit 3be8f4a): current builds write ch_0.00.bin;
# older builds wrote ch0.bin. Accept either.
CH0=""
for cand in "$WD/ch0.bin" "$WD/ch_0.00.bin"; do
    if [ -f "$cand" ]; then CH0="$cand"; break; fi
done
if [ -z "$CH0" ]; then
    CH0=$(find "$WD" \( -name "ch0.bin" -o -name "ch_0.00.bin" \) -type f 2>/dev/null | head -n 1)
fi
if [ -z "$CH0" ] || [ ! -f "$CH0" ]; then
    echo "ERROR: no ch0.bin found under $WD (expected the solver's initial dump)" >&2
    exit 2
fi

echo "checker: $CHK"
python3 "$CHK" --ch0 "$CH0" --ch-s "$WD/ch_s.bin"
