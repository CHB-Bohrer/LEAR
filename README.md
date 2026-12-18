# LEAR

**Localization Error Reduction for multi-loci microscopy.** Chromatin tracing measures where many genomic loci sit in each cell, and every position is off by a localization error about as large as the distances being studied. LEAR removes part of that error after the fact.

The idea: across many traces, the error of one locus inflates the variance of its distance to *every* other locus by the same amount. LEAR finds the per-trace correction that removes exactly that excess variance from all nearby distances at once, and in doing so removes part of the error itself.

| | before | after (default solver) |
|---|---|---|
| mean localization error, example data (σ = 100 nm) | 79.9 nm | 60.8 nm |
| contact-map error | 0.135 | 0.024 |
| run time | about 1 h (original script) | 3.5 s on a laptop CPU |

## Install

```bash
pip install -e .            # numpy, pandas, matplotlib
pip install torch           # for the default solver and GPU support (CUDA or Apple)
lear info                   # shows whether a GPU is used
```

## Use

Command line, with data in the original layout (one folder per dimension, `1.npy` … `N.npy`):

```bash
lear example -o lear_example                     # writes the user-guide example data
lear correct lear_example/Trajectories_Error_X_129_N100nm --sigma 100 -o corrected_X
lear evaluate corrected_X --truth lear_example/Ground_Truth_Trajectories_True_X_129 \
              --observed lear_example/Trajectories_Error_X_129_N100nm
```

3-D data: give one folder per dimension (`lear correct X/ Y/ Z/ --sigma 60 60 120 -o cX cY cZ`) or one table (`lear correct traces.csv -o corrected.csv`, columns `trace, locus, x, y, z` and optional `sigma_x, sigma_y, sigma_z`). Without `--sigma`, LEAR estimates it from the data (`lear estimate-sigma ...`).

Python:

```python
import lear
traces = lear.load_table("traces.csv")              # or lear.load_npy_folder([...])
result = lear.correct(traces, sigma=traces.sigma)  # per-localization sigma, or one number
lear.to_table(result.corrected, "corrected.csv")
```

## Per-localization uncertainty

Each localization can have its own σ (from the fitter's precision, from photon counts with `lear.sigma_from_photons`, or one number for all). LEAR uses it in the variance targets, in their uncertainty, and in the search, where a noisier localization is allowed to move further. When spots differ in precision this matters a lot: with a log-normal spread of 0.6 the error reduction rises from 16% (average σ only) to 26% (per-localization σ).

## Solvers

| `method=` | what | when |
|---|---|---|
| `sign` (default) | LEAR objective, parallel sign descent; GPU | best LEAR results, fast |
| `greedy` | the original 2023 random search, vectorized (same results, about 170x faster); `n_runs=k` averages k runs | reproducing old results; `n_runs=4` for a small gain |
| `adam`, `lbfgs`, `joint` | LEAR objective with other optimizers | comparison |
| `hybrid` | average of `sign` and `gebc` | lowest error with LEAR-quality contact maps in every benchmark; candidate default |
| `gebc` | scale-mixture GEB's correction scaled per locus to the LEAR variance target (no shrinkage) | best on simulations; fast |
| `gebm` | GEB with a per-cell compaction scale (EM), posterior σ per localization | lowest per-position error; shrinks distances |
| `geb` | Gaussian empirical Bayes posterior mean, with posterior σ per localization and optional imputation of missing loci | lowest per-position error; shrinks distances, so not for contact maps |

The comparison, with figures, is in the design document.

## Documentation

* **Tutorial:** an interactive narrated tour on the [Bohrer Lab website](https://chb-bohrer.github.io/tutorials.html#lear).
* **Design document** (`docs/main.pdf`, built by GitHub Actions on every push and published under Releases): how each part works, why, and validation against ground truth.
* `legacy/` holds the original script and notebook; `User_Guide_and_Example_Data.zip` the original user guide.

Questions: Christopher H. Bohrer.
