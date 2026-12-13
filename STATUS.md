# Status

**Project:** LEAR — localization error reduction for multi-loci microscopy, as a Python package with GPU support.
**Updated:** 2026-12-13

## Where things stand
- `lear` package works end to end: loaders (original folders, CSV), six solvers, per-localization sigma, sigma estimation, simulator, metrics, CLI. 15 tests pass.
- Default solver `sign` beats the original script on the example (60.8 vs 61.3 nm, contact error 0.024 vs 0.024) in 3.5 s on CPU; `greedy` reproduces the original exactly.
- Per-localization sigma raises the error reduction from 16% to 26% when spot precision varies (spread 0.6).
- Design document `docs/main.pdf` (10 pages) with 6 validation checks, all PASS; GPU timing not yet run on a GPU.
- Interactive narrated tutorial prepared for the website (separate PR in CHB-Bohrer.github.io).

## Last session (2026-12-13, Claude, owner away)
- Built the package, the benchmark of optimizers, the design document and checks, CI workflows, tutorial.
- Decisions D003-D010 in `docs/sections/A_decisions.tex` were made without the owner: please review.

## Next
- [ask] Review the decisions D003-D010 and the default solver choice (sign descent).
- [ask] Run `python validation/run.py gpu_scaling` on the GPU PC and commit the outputs (fills in GPU timings).
- [auto] Build the narrated movie from `tutorials/01_lear_quickstart.yaml` (GitHub workflow does it) and add it to the website tutorial page.
- [auto] Try a bootstrap over traces for tau (noted in the original comments) and compare.
- [ask] Test on a real 3-D data set with fitter-reported per-spot precisions.

## Waiting on the owner
- Review and merge the two pull requests (LEAR, website).

## Where to look
- `README.md` — install and use; `docs/main.pdf` — how it works and validation
- `validation/run.py`, `docmap.yaml` — checks; `THOUGHTS.md` — parked ideas
