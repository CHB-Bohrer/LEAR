# Status

**Project:** LEAR — localization error reduction for multi-loci microscopy, as a Python package with GPU support.
**Updated:** 2026-12-24

## Where things stand
- `lear` package works end to end: loaders (original folders, CSV), nine solvers, per-localization sigma, sigma estimation, simulator, metrics, CLI. 27 tests pass.
- Default solver `sign` beats the original script on the example (60.8 vs 61.3 nm, contact error 0.024 vs 0.024); `greedy` reproduces the original exactly. `hybrid` is the candidate default (D014).
- Per-localization sigma raises the error reduction from 16% to 26% when spot precision varies (spread 0.6).
- Design document `docs/main.pdf` with 7 validation checks, all PASS; GPU timing not yet run on a GPU. Decisions D001-D018.
- Tutorials: the interactive tour is live on the lab website and speaks with recorded clips (Kokoro `af_heart`, 83 sentences; clips and recording tools are in the website repo, `tools/tour_audio/`). The 3-minute movie is built by GitHub at each push with the same voice (Releases, "Tutorials (latest)") and is linked from the website's tutorials page.

## Last session (2026-12-22, Claude, cloud session; the owner asked for every project to be moved forward)
- (auto) Tried tau from a bootstrap over traces, the open point of D004, and a debiased closed form: sign descent on four cases, five noise draws each (`research/tau_estimate.py`). The bootstrap lowered the error reduction by 0.07 to 0.14 points on every case; the debiased form was within noise. The closed form stays (D018). Made without the owner: please review.
- (auto) Tutorial voice: the movie builder used the Microsoft online voice; it now uses Kokoro `af_heart` first (`tools/make_tutorial.py`, tutorials workflow). The website tour had no recorded clips, so visitors heard the browser's built-in voice; clips are now published.
- (auto) `pyproject.toml`: license field in the form setuptools requires from February 2027. `research/` is marked as outside the documented modules.

## Next
- [ask] Review the decisions made without the owner (D003-D014, D018); decide whether `hybrid` becomes the default.
- [auto] On the GPU PC (owner's go-ahead 2026-12-24: "get the GPUs in use"; the PC has two now): note both cards from `nvidia-smi` here, then `python validation/run.py gpu_scaling` and commit the outputs (fills in GPU timings, now including hybrid). The check times one device; comparing the two cards is the owner's call. `<Dropbox>/Projects/LEAR` did not exist on 2026-12-24: the first `tools/sync_to_dropbox.py` creates it.
- [ask] Test on a real 3-D data set with fitter-reported per-spot precisions.
- [ask] `pyproject.toml` declares the MIT license but the repository has no LICENSE file: add one?
- [ask] `legacy/Method_Run_This.py` prints the NIH e-mail address as contact and `README.md` names none: add a current contact to the README (legacy files stay unchanged)?

## Waiting on the owner
- The four questions above. If the tutorial voice should change again: `voice:` in the tutorial YAML, and `--voice` in the website's `tools/tour_audio/make_tour_clips.py`.

## Paths
Paths come from `local_paths.yaml`; to relocate Dropbox folders, edit that file and run `python tools/paths.py --check`.

## Where to look
- `README.md` — install and use; `docs/main.pdf` — how it works and validation
- `validation/run.py`, `docmap.yaml` — checks; `THOUGHTS.md` — parked ideas; `research/` — experiments that were not adopted
