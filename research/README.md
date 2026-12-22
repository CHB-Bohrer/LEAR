# Research scripts

Exploratory scripts behind decisions D017 (empirical prior by deconvolution) and D018 (how tau
is estimated) in `docs/sections/A_decisions.tex`. They are not part of the package or the validation checks.

- `harness.py`: builds the benchmark cases (bundled example, heterogeneous-error copy,
  1-D simulation) and the scoring helpers.
- `deconvolution_prior.py`: fits an extreme-deconvolution Gaussian-mixture prior that
  accounts for each localization's known error, then scores the raw posterior, its
  calibrated version and the hybrid with sign descent on four cases.
- `deconvolution_prior_with_compaction.py`: the same with a per-cell compaction scale.

- `tau_estimate.py` (decision D018): compares three ways to estimate the uncertainty tau of the
  variance targets (the package's closed form, a debiased form, and the sampling variance a
  bootstrap over traces measures) with sign descent on four cases and several noise draws.

Run from this folder with the package installed (`pip install -e .`):
`cd research && python deconvolution_prior.py` or `python tau_estimate.py 5`
