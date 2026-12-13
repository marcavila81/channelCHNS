# Validation and sanity checks for channelCHNS

This directory lets anyone who downloads the code check their build/run
against reference results, and gives fast smoke tests for solver changes.

## Layout

Shared harness at the root, one directory per validation case:

    run_case.py                      json -> case.in -> run binary -> analysis
    analysis.py                      metrics + oracle check + plots (writes metrics.json + PNGs)
    gen_ic.py                        YL initial-condition generator (case2): writes the
                                     restart files ch_s.bin/ux_s.bin/uy_s.bin/uz_s.bin in the
                                     code's packed spectral layout + member profile
    validation.tex / validation.pdf  oracle/gate documentation: per case the
                                     reference solution, the gates, what each
                                     case certifies and does not, plus the
                                     regression oracle suite (Section 7)
    convergence.tex                 companion document (compile alongside
                                     validation.tex): the convergence and
                                     long-time evidence behind the gates
                                     (ladders, dt threshold, dt-scan,
                                     long-time runs, contrast scan).
                                     Observations, not gates.
    campaign/                        committed figures of the extended-campaign
                                     runs (long80, arm B, arm A; used by
                                     convergence.tex; observations, not gates)
    case1_static_cap/                case 1: static sessile drop at Bo = 0
        case1_static_cap_th50_Bo0.json   full validation case (oracle + reference metrics)
        sanity_th50_Bo0_coarse.json      fast smoke test (coarse grid, larger Cn, short run)
        reference/                       committed reference outputs (metrics.json, PNGs,
                                         ycg.txt, diag_v_int.txt, run_info.txt)
    case2_yl_equilibrium/            case 2: Young-Laplace equilibrium drop
        case2_yl_equilibrium_fast.json   case definition (oracle + reference metrics)
        ic/                              committed case2 IC inputs (checksum-pinned)
        reference/                       committed reference outputs of case2
    case3_detachment_rise/           case 3: buoyant detachment from the wall
    case4_capwave/                   case 4: decaying capillary wave, four arms
                                         (matched/density/viscosity contrast),
                                         Prosperetti oracle + per-arm references

Each case JSON stores its paths relative to its own directory (the binary
is `../../code/wnCH_NS`), so the harness works unchanged from the new
layout.

## Validation case 1 (full)

Requires a GPU build of the code (`make -C ../../code`). Then:

    cd validation
    python run_case.py case1_static_cap/case1_static_cap_th50_Bo0.json --workdir /path/to/run/dir

This writes `case.in`, runs `../../code/wnCH_NS case.in` in the workdir
(outputs land in `<workdir>/output/`), then runs `analysis.py`, which
prints each metric with PASS/FAIL against the oracle and the delta vs the
reference values, and writes `metrics.json` + plots into the output dir.

Exit code 0 = oracle PASS. Reference outputs from the original run are in
`case1_static_cap/reference/` for comparison. Run outputs (the big .bin
restart/plane fields, run dirs) are NOT committed and are git-ignored; the
small text outputs and metrics of the reference runs are.

## Sanity case (fast, for solver tweaks)

    cd validation
    python run_case.py case1_static_cap/sanity_th50_Bo0_coarse.json --workdir /path/to/sanity \
        --build-flags "-DNY=65 -DNX=64 -DNZ=33 -DCn=0.05 -Ddt=1e-4"

The `build_flags` rebuild the code with a coarse grid (NY=65, NX=64, NZ=33),
larger Cahn number (Cn=0.05) and larger time step (dt=1e-4); the run itself is
short (t_tot=0.02), so the whole check takes seconds. Its oracle is loose on
purpose: it catches crashes, NaNs, missing files and large regressions.

Typical workflow when tweaking the solver: run the sanity case before and
after the change and compare `output_sanity/metrics.json` (or run the full
case1 for accuracy-critical changes).

## Case JSON format

    name / description           free text
    binary                       path to wnCH_NS relative to the case JSON
    build_flags                  optional Makefile FLAGS for a special build
    runtime_input                keys written to case.in (th_s, Bo, t_tot,
                                 dt_mp, dt_rms, dt_pln, dt_bin, outdir)
    compile_time                 the head.h setup the case assumes (grid, Cn, ...)
    oracle                       metric -> {expected, abs_tol} or {max}
    hard_checks                  files that must exist, all_finite flag
    reference                    reference metric values (case1)
    ic_files                     (case2) restart IC files copied into the workdir
                                 before the run, with ch_s_sha256 pinned

## Validation case 2 (YL equilibrium, restart IC)

    python gen_ic.py --NY 129 --NX 78 --NZ 39 --LX 3.0 --LY 5.0 --LZ 3.0 \
        --Cn 0.05 --th_s 54.0 --Bo 0.5021 --V_lam 0.7520 --outdir case2_yl_equilibrium/ic
    python run_case.py case2_yl_equilibrium/case2_yl_equilibrium_fast.json --workdir /path/to/run \
        --build-flags "-DNY=129 -DNX=78 -DNZ=39 -DLX=3.0 -DLY=5.0 -DLZ=3.0 \
        -DCn=0.05 -Ddt=5e-4 -Drho_r=0.95 -DRe=10 -Drestart=1"

The committed IC in `case2_yl_equilibrium/ic/` is the sxz3-grid member;
regenerate with gen_ic.py for other grids. The IC files ARE committed and
checksum-pinned: `run_case.py` copies them into the workdir and hard-fails
if the sha256 of `ch_s.bin` does not match the `ch_s_sha256` pinned in the
case JSON.

analysis.py takes the `case_type: yl_equilibrium` branch: landmark drift
(h, r0, rmax) between the first and last plane, volume/cg drift,
spurious-current caps, Ifrac settled slope, shape vs the member profile,
and a mu-flatness distribution (report-only on first use). The oracle gates
shape, currents and the honest Chebyshev-weighted volume `M_int_w`; the
indicator-based volume/cg/Ifrac-slope metrics are reported but not gated
(known interface-thickness redistribution at Cn=0.05; see validation.tex).

## Documentation

Two documents, compiled together from this directory:

- `validation.tex` (compiled to `validation.pdf`) is the certification
  document: the reference solution each case uses as an oracle, the gate
  tables, what each case certifies and, equally important, what it does
  not, plus the three-leg regression oracle suite for fast checks during
  solver work (O1 build sanity, O2 the case-2 gate, O3 the case-4
  contrast leg, and an optional determinism certificate;
  see its Section 7).
- `convergence.tex` is the research companion: the convergence and
  long-time evidence behind the gates (case ladders, the case-2 dt
  threshold, the case-4 dt-scan and long-time extension, the
  density/viscosity-contrast stability scan). Everything there is an
  observation, not a gate.

Reference values are deliberately not reproduced in either document;
they live in each case's `reference/` directory, tied to the code
version stamped in its `run_info.txt`. After any change to either
document, recompile with two pdflatex passes and commit the refreshed
PDF(s) together with the .tex change.
