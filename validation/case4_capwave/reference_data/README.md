# Case 4 (capillary-wave decay): external reference data and provenance

All four tables below are S. Popinet's reference data for the linear
two-fluid capillary wave (exact Prosperetti solution), used by the
Basilisk `capwave.c` test and the Gerris capwave test pages. They are the
rungs of the oracle ladder for `../prosperetti.py` (our own implementation
of the same exact solution, cross-checked against these tables on
2026-12-08).

Common to all four cases: a0 = 0.01, k = 2*pi (wavelength 1),
release from rest, amplitude column = crest height = |modal amplitude|,
time column = tau = omega0 * t.

## Fetch the tables (into this directory)

    curl -o prosperetti_matched.txt   http://gerris.dalembert.upmc.fr/gerris/tests/tests/capwave/prosperetti
    curl -o prosperetti_density10.txt http://gerris.dalembert.upmc.fr/gerris/tests/tests/capwave/density/prosperetti
    curl -o prosperetti_airwater.txt  http://gerris.dalembert.upmc.fr/gerris/tests/tests/capwave/air-water/prosperetti
    curl -o prosperetti_gravity.txt   http://gerris.dalembert.upmc.fr/gerris/tests/tests/capwave/gravity/prosperetti

Note: `prosperetti_matched.txt` is the Gerris capwave main-case table,
which carries the same data as Basilisk's `src/test/prosperetti.h`
(verified 2026-12-08: 738 rows, tau <= 24.9753, cadence 0.0338878; oracle
rmsRel 1.1e-5).  Do NOT fetch the basilisk.fr `prosperetti.h` URL with
curl: it serves an HTML source view, which `../prosperetti.py --check`
cannot parse (its parser needs two float tokens per line; a fetched HTML
page yields zero rows and aborts with an explicit error since 2026-12-08).
`run_ladder.sh` checks each fetched file for HTML before running the
ladder.

## Case parameters

| case      | rho_top | rho_bot | mu_top               | mu_bot   | sigma | g  | omega0        |
|-----------|---------|---------|----------------------|----------|-------|----|---------------|
| matched   | 1       | 1       | 0.0182571749236      | same     | 1     | 0  | 11.1366559937 |
| density10 | 1       | 0.1     | 0.0182571749236      | same     | 1     | 0  | 15.016663878  |
| airwater  | 0.0012  | 1       | 3.276e-4             | 0.0182571749236 | 1 | 0 | 15.74017    |
| gravity   | 0.1     | 1       | 0.0182571749236      | same     | 0     | 50 | 16.032448313  |

omega0^2 = k*(sigma*k^2 + g*(rho_bot - rho_top))/(rho_top + rho_bot).
Sources: `capwave.c` (matched, https://basilisk.fr/src/test/capwave.c:
event cadence 3.04290519077e-3, run to t = 2.2426211256, scaling
t*11.1366559937); the Gerris .gfs case files in the same directories as
the tables (density10: identical viscosities, T=1 above / T=0.1 below;
air-water: `SourceViscosity 0.0182571749236*MU(T1)`, air above; gravity:
acceleration 50 with hydrostatic subtraction, sigma = 0, "reduced
pressure" 45 = g*delta-rho).

## Ladder results (our oracle vs these tables, 2026-12-08)

    case        rows  rmsRel     max|D|/a0
    matched      737  1.1e-5     1.5e-5
    density10    738  8.3e-5     1.2e-4
    airwater     799  2.3e-5     3.9e-5
    gravity      738  8.7e-5     1.2e-4

Deviations concentrate at |a|-zero crossings and are consistent with the
tables' own numerical precision (at extrema our oracle matches the tables
to their printed 5-6 digits, e.g. tau=3.37923: table 7.8043e-3, oracle
7.804239e-3). Our oracle's M-convergence (96 -> 192 Talbot nodes, same r)
is below 1e-8 relative.

## Reproduce the ladder check locally

    cd ../
    python3 prosperetti.py --selftest
    python3 prosperetti.py --check reference_data/prosperetti_matched.txt   matched
    python3 prosperetti.py --check reference_data/prosperetti_density10.txt density10
    python3 prosperetti.py --check reference_data/prosperetti_airwater.txt  airwater
    python3 prosperetti.py --check reference_data/prosperetti_gravity.txt   gravity

PASS guidance: rmsRel < 3e-4 (the tables' own precision is the floor).

## Numerical caution (measured 2026-12-08)

The fixed-Talbot parameter r must enclose the oscillatory pole pair
(pi*r/(2*t) > Im s_pole) but the exp(r) cancellation in double precision
costs digits: r in [16, 22] is the sweet spot for these parameters;
r = 28 loses ~4 digits (verified against the tables). Do not raise r
blindly.
