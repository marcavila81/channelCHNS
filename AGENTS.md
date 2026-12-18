# AGENTS.md — channelCHNS project rules

## Where things run (READ FIRST, EVERY SESSION)

- **This repo has two homes. Never confuse them.**
  - **Marc's Mac (local clone)**: editing, commits, git work, and ALL Python
    analyses (numpy, matplotlib, pandas, compare_YL.py, plotting, CSV/YL
    reference work). Python runs locally on the Mac. The Mac has NO NVIDIA
    GPU: never compile with nvcc here, never run wnCH_NS here, never suggest
    running either locally.
  - **The cluster (ZARM, B200 node)**: ALL builds (make/nvcc) and ALL wnCH_NS
    runs happen there, over SSH. Connection details are in AGENTS.local.md
    (gitignored). READ IT at the start of any session that builds or runs.
    If it is missing, ASK Marc — do not guess, and do not run on the Mac.
    Runs are long (hours): launch with nohup or inside tmux, then poll;
    never block a session on a live run.
- Flow for changes needing both: edit + commit locally, git pull on the
  cluster, build and run there, scp outputs (ycg.txt, diag_v_int.txt,
  pln_*.bin, *.png) back to the Mac, analyse locally.
- Validation is sacred: never modify or delete golden-case outputs; compare
  with tolerance, not bitwise; the oracle-validated tag is the reference.

## Conventions
- Develop on main, no feature branches.
- case.in = runtime inputs; Rad/rho_r/mu_r/Re/dt are compile-time via
  make FLAGS="-DRad=... -Drho_r=..." (#ifndef-guarded in head.h).
- Nondimensionalisation: U=sqrt(gR), Fr=1, the carrier (liquid) is the
  reference phase, rho_r<=1, internal Weber slot We = Bo/(1-rho_r).
- SECURITY: this repository is PUBLIC. Never commit hostnames, usernames,
  SSH details, credentials or cluster-specific absolute paths — they belong
  in AGENTS.local.md only. Before committing docs or scripts, scan them.

## Vibe session protocol — V2-E campaign work (added 2026-12-18)

This section OVERRIDES the general flow above while V2-E campaign blocks are
in force. Where it is silent, the rules above stand.

### Git during the V2-E freeze
- NEVER commit, push, pull, merge, rebase, or sync as part of a V2-E campaign
  block. Marc performs ALL git operations himself. (This temporarily overrides
  the "edit + commit locally, git pull on the cluster" flow above.)
- Work happens on the branch/worktree as checked out (currently `v2e`, off
  main). Main stays untouched. (This temporarily overrides "develop on main".)
- Read-only git for reporting is allowed: report the exact commit hash and
  dirty state at campaign start (`git rev-parse HEAD`, `git status --porcelain`).
- NEVER commit, push, or leak anything from AGENTS.local.md (standing security
  rule, reinforced).

### Campaign execution
- Task blocks are self-contained and pre-registered: follow the frozen config
  keys exactly (grid, IC, dt values, flags). Never regenerate, substitute, or
  re-seed an IC a block says is reused; verify by hash when one is given.
- Pre-registered decision rules (gate ladders, verdict branches, STOP clauses)
  execute literally. If data lands outside the registered branches, STOP and
  report; do not improvise alternatives.
- GPU discipline: one explicit CUDA_VISIBLE_DEVICES per arm; card-freeness
  check before every big run; abort-if-fail smoke per arm; a failed smoke
  kills only its own arm.
- No source edits during a no-code campaign; a code change must be named in
  the block.
- Cluster campaigns run in their own workdir (~/batch_*) and never share state
  between clusters.

### Crash forensics and measurement honesty
- rc == 0 does not mean a run was clean. At short t_tot the loop can end
  before a guard fires: read E(t), umax(t), cmax/cmin, and the high-k band
  before verdicts. State column-numbering conventions explicitly.
- Report the first non-finite quantity, the step/time it appears, and the
  ignition region.
- Verbatim numbers as printed; state tool + version (e.g. nsys 2026.1.3);
  disclose every deviation, artifact, and anomaly plainly; no silent fixes or
  quiet reruns.
- Label claims: verified (measured/source-read), inferred (derived),
  hypothesis (untested). Numbers and attribution only in reports; no
  speculation.
- Profiling: use production diagnostic cadence, or explicitly exclude
  diag/IO kernels from kernel-share quotes; state the cadence either way.

### Reporting
- One verbatim paste block ending with the stamp named in the block, then
  STOP: no further runs, no pushes, no sync.
- Include: per-run tables with banner lines, anchor/gate lines with certified
  reference numbers side by side, a deviations section (write "none" if
  none), and the exact paths of run data.
- Raw numbers over adjectives; every verdict re-derivable from the report
  alone. English, plain, flag uncertainty.

If this section conflicts with a task block, the stricter rule wins; if that
seems wrong, STOP and ask in the report.
