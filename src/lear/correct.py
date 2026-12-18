"""One call to correct a data set: :func:`correct`."""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .data import ArrayLike, Traces, broadcast_sigma
from .moments import pair_stats, sigma_too_large

METHODS = {
    "sign": "LEAR objective, sign descent with step halving (PyTorch, GPU if available). Default.",
    "adam": "LEAR objective, gradient descent with Adam (PyTorch).",
    "lbfgs": "LEAR objective, L-BFGS quasi-Newton (PyTorch).",
    "joint": "LEAR objective for all loci together, matching true distance variances (PyTorch).",
    "greedy": "The original 2023 random search, vectorized over loci (NumPy).",
    "gebc": "GEB direction scaled per locus to the LEAR variance target: GEB's weighting without its shrinkage (NumPy).",
    "hybrid": "Average of sign descent and calibrated GEB: best overall in the benchmarks (PyTorch + NumPy).",
    "gebm": "GEB with a per-cell compaction scale fitted by EM (scale mixture); posterior sigma; shrinks distances.",
    "geb": "Gaussian empirical Bayes posterior mean: lowest per-localization error, shrinks distances (NumPy/PyTorch).",
}


@dataclass
class Result:
    """Output of :func:`correct`.

    corrected : Traces with corrected positions (same shape as the input).
    delta     : (n_traces, n_loci, n_dims) correction added to each position.
    method    : solver used.
    info      : per-dimension solver details (time, iterations, loss, device).
    sigma_after : for ``geb`` and ``gebm``, the posterior uncertainty of each corrected coordinate.
    """

    corrected: Traces
    delta: np.ndarray
    method: str
    info: list = field(default_factory=list)
    sigma_after: Optional[np.ndarray] = None
    seconds: float = 0.0

    def summary(self) -> str:
        lines = [f"LEAR ({self.method}) on {self.corrected!r} in {self.seconds:.1f} s"]
        for d, inf in zip(self.corrected.dims, self.info):
            bits = [f"{k}={v}" for k, v in inf.items() if k in ("device", "iterations", "accepted", "skipped_loci")]
            lines.append(f"  {d}: mean |correction| {np.nanmean(np.abs(self.delta[..., self.corrected.dims.index(d)])):.1f} nm; "
                         + ", ".join(bits))
        return "\n".join(lines)


def _gpu_or_none(device):
    """The GEB family runs in NumPy on the CPU (fastest there) and in PyTorch on a GPU."""
    from .backend import torch_available
    if device in (None, "cpu") or not torch_available():
        return None
    from .backend import resolve_device
    return device if resolve_device(device).type == "cuda" else None


def correct(traces: Traces, sigma: Optional[ArrayLike] = None, method: str = "sign", window: int = 25,
            min_pairs: int = 10, min_localizations: int = 20, device: Optional[str] = "auto",
            seed: int = 0, verbose: bool = False, **solver_options) -> Result:
    """Reduce the localization error of every localization in ``traces``.

    Parameters
    ----------
    traces : the data (:class:`lear.Traces`).
    sigma : localization error (nm). Scalar, per dimension, per locus, per
        localization, or a full array (see :func:`lear.data.broadcast_sigma`).
        Defaults to ``traces.sigma``.
    method : one of :data:`METHODS`.
    window : partner loci within this many loci of the target are used
        (the original ``loci_to_include``; 25 is a good default).
    min_pairs : a target/partner pair needs more than this many traces.
    min_localizations : loci localized in fewer traces are left unchanged.
    device : "auto", "cuda", "mps" or "cpu" for the PyTorch solvers.
    solver_options : passed to the solver (e.g. ``lr``, ``max_iter``,
        ``step_divisor``, ``impute``). For ``greedy``, ``n_runs=k`` averages
        k independent random searches (an ensemble; slightly lower error, k times slower).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {list(METHODS)}")
    if sigma is None:
        if traces.sigma is None:
            raise ValueError("give the localization error: sigma=... (nm), or set traces.sigma")
        S = traces.sigma
    else:
        S = broadcast_sigma(sigma, traces.positions)
    t0 = time.time()
    if method in ("geb", "gebm", "gebc", "hybrid") and "geb_device" not in solver_options:
        solver_options["geb_device"] = _gpu_or_none(device)
    pos = traces.positions
    n, L, nd = pos.shape
    delta = np.zeros_like(pos)
    out = pos.copy()
    sig_after = np.full_like(pos, np.nan) if method in ("geb", "gebm") else None
    infos = []
    for d in range(nd):
        X = pos[:, :, d]
        S2 = S[:, :, d] ** 2
        ok = ~np.isnan(X)
        keep = ok.sum(0) >= min_localizations
        skipped = [int(i) for i in np.where(~keep)[0]]
        Xk, S2k = X[:, keep], S2[:, keep]
        name = traces.dims[d]
        st_check = pair_stats(Xk, S2k, window=window, min_pairs=min_pairs, joint=True)
        frac_bad = sigma_too_large(st_check, name)
        del st_check
        if method == "greedy":
            from .solvers.greedy import solve_greedy
            st = pair_stats(Xk, S2k, window=window, min_pairs=min_pairs)
            opts = dict(solver_options)
            n_runs = int(opts.pop("n_runs", 1))
            runs = [solve_greedy(st, np.sqrt(S2k), seed=seed + d + 1000 * r, verbose=verbose, **opts)
                    for r in range(n_runs)]
            dk = np.mean([r[0] for r in runs], axis=0)
            info = runs[0][1]
            if n_runs > 1:
                info["n_runs"] = n_runs
                info["seconds"] = round(sum(r[1].get("seconds", 0) for r in runs), 2)
            Ck = Xk + dk
        elif method == "gebc":
            from .solvers.calibrated import solve_gebc
            opts = dict(solver_options)
            dk, info = solve_gebc(Xk, S2k, window=window, min_pairs=min_pairs,
                                  device=opts.pop("geb_device", None), **opts)
            Ck = Xk + dk
        elif method == "hybrid":
            from .backend import torch_available
            if not torch_available():
                raise ImportError("method 'hybrid' needs PyTorch (pip install torch); 'gebc' runs without it")
            from .solvers.gradient import solve_gradient
            from .solvers.calibrated import solve_gebc
            opts = dict(solver_options)
            wgt = float(opts.pop("hybrid_weight", 0.5))
            geb_dev = opts.pop("geb_device", None)
            opts.setdefault("lr", 0.025)
            d1, i1 = solve_gradient(Xk, S2k, window=window, min_pairs=min_pairs, optimizer="sign",
                                    device=device, verbose=verbose, **opts)
            d2, i2 = solve_gebc(Xk, S2k, window=window, min_pairs=min_pairs, device=geb_dev)
            dk = wgt * d1 + (1 - wgt) * d2
            info = {"device": i1.get("device"), "iterations": i1.get("iterations"), "hybrid_weight": wgt,
                    "kappa": i2["kappa"], "seconds": round(i1.get("seconds", 0) + i2["seconds"], 2)}
            Ck = Xk + dk
        elif method in ("sign", "adam", "lbfgs", "joint"):
            from .backend import torch_available
            if not torch_available():
                raise ImportError(f"method {method!r} needs PyTorch (pip install torch); "
                                  "method='greedy' or 'geb' run without it")
            from .solvers.gradient import solve_gradient
            opts = dict(solver_options)
            opts.setdefault("optimizer", {"lbfgs": "lbfgs", "sign": "sign"}.get(method, "adam"))
            if opts["optimizer"] == "sign":
                opts.setdefault("lr", 0.025)
            dk, info = solve_gradient(Xk, S2k, window=window, min_pairs=min_pairs, joint=(method == "joint"),
                                      device=device, verbose=verbose, **opts)
            info.pop("loss_history", None)
            Ck = Xk + dk
        else:  # geb, gebm
            from .solvers.bayes import solve_geb, solve_gebm
            opts = dict(solver_options)
            geb_dev = opts.pop("geb_device", None)
            Ck, info = (solve_gebm if method == "gebm" else solve_geb)(Xk, S2k, min_pairs=min_pairs,
                                                                        device=geb_dev, **opts)
            info.pop("trace_scale", None)
            sig_after[:, keep, d] = info.pop("posterior_sigma")
            info.pop("C", None); info.pop("mu", None)
            dk = np.where(ok[:, keep], Ck - Xk, 0.0)
            if solver_options.get("impute"):
                out[:, keep, d] = Ck
        info["skipped_loci"] = skipped
        info["sigma_too_large_fraction"] = round(frac_bad, 4)
        infos.append(info)
        dfull = np.zeros((n, L))
        dfull[:, keep] = np.where(ok[:, keep], dk, 0.0)
        delta[:, :, d] = dfull
        if not (method in ("geb", "gebm") and solver_options.get("impute")):
            out[:, :, d] = X + dfull
        if verbose:
            print(f"[{name}] {method}: done in {info.get('seconds', 0):.1f} s"
                  + (f", skipped loci {skipped} (too few localizations)" if skipped else ""))
    corrected = Traces(out, None, traces.trace_ids.copy(), traces.dims)
    if sig_after is not None:
        corrected.sigma = np.where(np.isnan(out), np.nan, sig_after)
    return Result(corrected, delta, method, infos, sig_after, time.time() - t0)
