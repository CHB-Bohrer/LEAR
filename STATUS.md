# Status

**Project:** LEAR — localization error reduction for multi-loci microscopy, as a Python package with GPU support.
**Updated:** 2026-12-18

## Where things stand
- `lear` package works end to end: loaders (original folders, CSV), nine solvers, per-localization sigma, sigma estimation, simulator, metrics, CLI. 20 tests pass.
- Default solver `sign` beats the original script on the example (60.8 vs 61.3 nm, contact error 0.024 vs 0.024) in 3.5 s on CPU; `greedy` reproduces the original exactly.
- Per-localization sigma raises the error reduction from 16% to 26% when spot precision varies (spread 0.6).
- Design document `docs/main.pdf` (12 pages) with 7 validation checks, all PASS; GPU timing not yet run on a GPU.
- Interactive narrated tutorial prepared for the website (separate PR in CHB-Bohrer.github.io).

## Last session (2026-12-13/14, Claude, owner away)
- Built the package, the benchmark of optimizers, the design document and checks, CI workflows, tutorial.
- Overnight, on request: non-gradient approaches on four data sets (check `new_solvers`, doc section 4.6). Real cells vary in compaction, so added `gebm` (scale-mixture GEB, EM), `gebc` (its correction rescaled to the LEAR target), `hybrid` (0.5 sign + 0.5 gebc: lower error than sign on every data set, contact maps as good) and `greedy` ensembles (`n_runs`). Sign stays default; hybrid is the candidate (D014). Website tour has a new scene.
- Decisions D003-D014 in `docs/sections/A_decisions.tex` were made without the owner: please review.

## Next
- [ask] Review the decisions D003-D014; decide whether `hybrid` becomes the default.
- [ask] Run `python validation/run.py gpu_scaling` on the GPU PC and commit the outputs (fills in GPU timings, now including hybrid).
- [auto] Build the narrated movie from `tutorials/01_lear_quickstart.yaml` (GitHub workflow does it) and add it to the website tutorial page.
- [auto] Try a bootstrap over traces for tau (noted in the original comments) and compare.
- [ask] Test on a real 3-D data set with fitter-reported per-spot precisions.

## Waiting on the owner
- Review and merge the two pull requests (LEAR, website).

## Paths
Paths come from `local_paths.yaml`; to relocate Dropbox folders, edit that file and run `python tools/paths.py --check`.

## Where to look
- `README.md` — install and use; `docs/main.pdf` — how it works and validation
- `validation/run.py`, `docmap.yaml` — checks; `THOUGHTS.md` — parked ideas
