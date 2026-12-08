#!/bin/bash
# Case-4 oracle ladder: fetch Popinet's reference tables and reproduce checks.
# Run from anywhere:  bash run_ladder.sh
set -e
cd "$(dirname "$0")"
D=reference_data

# matched: Gerris capwave main-case table (same data as Basilisk's
# src/test/prosperetti.h, verified 2026-12-08: 738 rows, tau <= 24.9753,
# cadence 0.0338878; oracle rmsRel 1.1e-5).  NOTE: the basilisk.fr URL
# serves an HTML source view to curl, which the table parser cannot read.
U1=http://gerris.dalembert.upmc.fr/gerris/tests/tests/capwave/prosperetti
U2=http://gerris.dalembert.upmc.fr/gerris/tests/tests/capwave/density/prosperetti
U3=http://gerris.dalembert.upmc.fr/gerris/tests/tests/capwave/air-water/prosperetti
U4=http://gerris.dalembert.upmc.fr/gerris/tests/tests/capwave/gravity/prosperetti

curl -fsSL -o $D/prosperetti_matched.txt   $U1
curl -fsSL -o $D/prosperetti_density10.txt  $U2
curl -fsSL -o $D/prosperetti_airwater.txt   $U3
curl -fsSL -o $D/prosperetti_gravity.txt    $U4

# sanity: every fetched file must be a numeric table, not an HTML page
for f in $D/prosperetti_*.txt; do
  if head -1 "$f" | grep -qi '<!doctype\|<html'; then
    echo "FATAL: $f is not a numeric table (HTML fetched?)"
    exit 1
  fi
done

python3 prosperetti.py --selftest
python3 prosperetti.py --check $D/prosperetti_matched.txt   matched
python3 prosperetti.py --check $D/prosperetti_density10.txt density10
python3 prosperetti.py --check $D/prosperetti_airwater.txt  airwater
python3 prosperetti.py --check $D/prosperetti_gravity.txt   gravity

echo "LADDER DONE"
