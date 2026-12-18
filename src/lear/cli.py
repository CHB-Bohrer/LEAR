"""Command line: ``lear <command> ...`` (run ``lear -h``)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _load(inputs, n_loci=None, sigma_inputs=None, start=0, stop=None):
    from .data import load_npy_folder, load_table

    p = Path(inputs[0])
    if p.is_file():
        return load_table(p)
    return load_npy_folder(inputs, n_loci=n_loci, sigma_folders=sigma_inputs, start=start, stop=stop)


def _save(traces, outs, fmt):
    from .data import save_npy_folder, to_table

    if fmt == "csv" or (len(outs) == 1 and outs[0].endswith((".csv", ".tsv"))):
        to_table(traces, outs[0])
    else:
        if len(outs) != traces.n_dims:
            outs = [str(Path(outs[0]) / d.upper()) for d in traces.dims] if len(outs) == 1 and traces.n_dims > 1 else outs
        save_npy_folder(traces, outs)


def cmd_info(a):
    from . import __version__, backend
    print(f"LEAR {__version__}")
    print(backend.describe())


def cmd_correct(a):
    from .correct import correct
    from .uncertainty import estimate_sigma

    tr = _load(a.input, a.n_loci, a.sigma_folder, a.start, a.stop)
    print(tr)
    if a.sigma is not None:
        sigma = a.sigma[0] if len(a.sigma) == 1 else np.array(a.sigma)
    elif tr.sigma is not None:
        sigma = None
    else:
        sigma = estimate_sigma(tr)
        print(f"No sigma given: estimated from the data as {np.round(sigma, 1)} nm (per dimension).")
    opts = {}
    if a.max_iter:
        opts["max_iter"] = a.max_iter
    if a.n_runs > 1:
        if a.method != "greedy":
            raise SystemExit("--n-runs applies to --method greedy only")
        opts["n_runs"] = a.n_runs
    res = correct(tr, sigma=sigma, method=a.method, window=a.window, device=a.device, seed=a.seed,
                  verbose=not a.quiet, **opts)
    print(res.summary())
    _save(res.corrected, a.out, a.format)
    if a.save_delta:
        np.save(a.save_delta, res.delta)
    print(f"Corrected traces written to {', '.join(a.out)}")


def cmd_estimate(a):
    from .uncertainty import estimate_sigma, sigma_upper_bound

    tr = _load(a.input, a.n_loci)
    s, lo, hi = estimate_sigma(tr, n_boot=a.boot, return_ci=True)
    ub = sigma_upper_bound(tr)
    for d, name in enumerate(tr.dims):
        print(f"{name}: sigma ~ {s[d]:.1f} nm (95% CI {lo[d]:.1f}-{hi[d]:.1f}); worst case from neighbours {ub[d]:.1f} nm")


def cmd_simulate(a):
    from .data import save_npy_folder
    from .simulate import simulate

    obs, truth = simulate(n_traces=a.traces, n_loci=a.loci, n_dims=a.dims, sigma=a.sigma,
                          sigma_spread=a.spread, detection=a.detection, seed=a.seed)
    out = Path(a.out)
    dims = obs.dims
    save_npy_folder(obs, [out / f"observed_{d.upper()}" for d in dims])
    save_npy_folder(truth, [out / f"truth_{d.upper()}" for d in dims])
    from .data import Traces
    save_npy_folder(Traces(obs.sigma, None, obs.trace_ids, dims), [out / f"sigma_{d.upper()}" for d in dims])
    print(f"Simulated {obs!r}\nwritten under {out}/ (observed_*, truth_*, sigma_*)")


def cmd_example(a):
    from .data import load_example, save_npy_folder

    obs, truth, info = load_example()
    out = Path(a.out)
    save_npy_folder(obs, [out / "Trajectories_Error_X_129_N100nm"])
    save_npy_folder(truth, [out / "Ground_Truth_Trajectories_True_X_129"])
    print(f"Example data (1390 traces x 42 loci, x, sigma = 100 nm) written to {out}/")


def cmd_evaluate(a):
    from .metrics import evaluate

    est = _load(a.input, a.n_loci)
    truth = _load(a.truth, est.n_loci)
    obs = _load(a.observed, est.n_loci) if a.observed else None
    res = {"corrected": evaluate(est, truth, obs, a.threshold)}
    if obs is not None:
        res["raw"] = evaluate(obs, truth, None, a.threshold)
    print(json.dumps(res, indent=2))


def main(argv=None):
    from .correct import METHODS

    ap = argparse.ArgumentParser(prog="lear", description="LEAR: reduce localization error in chromatin tracing data.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info", help="version and GPU status")
    s.set_defaults(fn=cmd_info)

    s = sub.add_parser("correct", help="correct traces")
    s.add_argument("input", nargs="+", help="one folder per dimension (numbered .npy traces) or one CSV/TSV table")
    s.add_argument("-o", "--out", nargs="+", required=True, help="output folder(s) (one per dimension) or a .csv file")
    s.add_argument("-s", "--sigma", type=float, nargs="+", help="localization error in nm (one value, or one per dimension)")
    s.add_argument("--sigma-folder", nargs="+", help="per-localization errors, same layout as the input folders")
    s.add_argument("-m", "--method", default="sign", choices=list(METHODS))
    s.add_argument("-w", "--window", type=int, default=25, help="partner loci on each side (default 25)")
    s.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    s.add_argument("--n-loci", type=int)
    s.add_argument("--start", type=int, default=0, help="first trace (0-based), like sizerstart")
    s.add_argument("--stop", type=int, help="stop before this trace, like sizerend")
    s.add_argument("--max-iter", type=int)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--n-runs", type=int, default=1, help="greedy only: average this many independent searches")
    s.add_argument("--format", choices=["folder", "csv"], default="folder")
    s.add_argument("--save-delta", help="also save the corrections as a .npy array")
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(fn=cmd_correct)

    s = sub.add_parser("estimate-sigma", help="estimate the localization error from the data")
    s.add_argument("input", nargs="+")
    s.add_argument("--n-loci", type=int)
    s.add_argument("--boot", type=int, default=200)
    s.set_defaults(fn=cmd_estimate)

    s = sub.add_parser("simulate", help="write simulated traces with known truth")
    s.add_argument("-o", "--out", required=True)
    s.add_argument("--traces", type=int, default=1000)
    s.add_argument("--loci", type=int, default=40)
    s.add_argument("--dims", type=int, default=3)
    s.add_argument("--sigma", type=float, default=80.0)
    s.add_argument("--spread", type=float, default=0.5, help="log-normal spread of per-localization errors (0 = equal)")
    s.add_argument("--detection", type=float, default=0.8)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_simulate)

    s = sub.add_parser("example", help="write the user-guide example data in the original folder layout")
    s.add_argument("-o", "--out", default="lear_example")
    s.set_defaults(fn=cmd_example)

    s = sub.add_parser("evaluate", help="compare corrected traces with the ground truth")
    s.add_argument("input", nargs="+")
    s.add_argument("--truth", nargs="+", required=True)
    s.add_argument("--observed", nargs="+")
    s.add_argument("--n-loci", type=int)
    s.add_argument("--threshold", type=float, default=150.0, help="contact distance (nm)")
    s.set_defaults(fn=cmd_evaluate)

    a = ap.parse_args(argv)
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # numpy all-NaN slices from missing loci
    a.fn(a)


if __name__ == "__main__":
    main()
