"""Gradient-based LEAR (PyTorch: CPU, CUDA or Apple GPU).

The variance-matching objective is a smooth polynomial in the corrections, so
instead of random moves it can be minimized with gradients for every trace and
every target locus at once:

.. math::  \\mathcal L(\\delta) = \\sum_a\\sum_j w_{aj}\\,\\frac{\\left(\\operatorname{Var}_n[d_{n,aj}+\\delta_{n,a}] - \\mu_{aj}\\right)^2}{2\\tau^2_{aj}}.

The problem has many more unknowns (one per trace) than constraints (one per
partner), so *which* minimizer is found depends on where the search starts and
how it moves. Like the original script we start from zero correction. We
parameterize :math:`\\delta_{n,a} = \\sigma_{n,a} z_{n,a}` and optimize
:math:`z`: a localization with twice the error moves twice as fast, which is
how per-localization uncertainty enters the search (it is equivalent to a
Gaussian prior :math:`\\delta_{n,a}\\sim N(0,\\sigma^2_{n,a})` on the path from
zero). Adam takes nearly sign-sized steps per coordinate, which is the smooth
analogue of the original plus-or-minus ``sigma/40`` moves.

``joint=True`` corrects all loci together: the displacement becomes
:math:`d_{aj}+\\delta_a-\\delta_j` and its variance is matched to the *true*
variance :math:`\\operatorname{Var}-\\overline{\\sigma_a^2}-\\overline{\\sigma_j^2}`.
"""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

from ..backend import default_dtype, resolve_device
from ..moments import pair_stats


def _chunks(L: int, n: int, budget: float):
    size = max(1, int(budget // max(1, n * L)))
    return [np.arange(i, min(L, i + size)) for i in range(0, L, size)]


def solve_gradient(X: np.ndarray, S2: np.ndarray, window: int = 25, min_pairs: int = 10,
                   optimizer: str = "adam", lr: float = 0.01, max_iter: int = 400, tol: float = 1e-7,
                   precondition: bool = True, joint: bool = False, device: Optional[str] = "auto",
                   dtype: Optional[str] = None, memory_budget: float = 1.5e8,
                   init: Optional[np.ndarray] = None, verbose: bool = False,
                   pair_covariance: bool = False, ridge: float = 0.05) -> tuple[np.ndarray, dict]:
    """Minimize the LEAR objective with Adam or L-BFGS for one dimension.

    Parameters
    ----------
    X, S2 : (n_traces, n_loci) positions and per-localization error variances.
    optimizer : "sign" (sign descent), "adam" or "lbfgs".
    lr : step in units of each localization's sigma (0.01 = sigma/100).
    max_iter : maximum iterations (Adam) / function evaluations (L-BFGS).
    tol : stop when the relative improvement over 25 iterations is below this.
    precondition : scale each correction by its sigma (see module doc).
    joint : correct all loci together instead of one target at a time.
    init : optional starting correction (n_traces, n_loci), e.g. from ``geb``.
    pair_covariance : weight the residuals of one target by the inverse covariance
        of its pair targets (they share the target's errors, see
        :func:`lear.moments.pair_precision`) instead of treating them as independent.
    memory_budget : elements of the (traces x targets x partners) tensor held at
        once; targets are processed in chunks to stay under it.

    Returns ``delta`` (n_traces, n_loci) and an info dict.
    """
    import torch

    dev = resolve_device(device)
    dt = default_dtype(dev, dtype)
    n, L = X.shape
    ok = ~np.isnan(X)
    sig = np.where(ok, np.sqrt(np.where(ok, S2, 1.0)), 0.0)
    if not precondition:
        sig = np.where(ok, np.nanmean(sig[ok]) if ok.any() else 1.0, 0.0)
    t0 = time.time()

    chunks = _chunks(L, n, memory_budget)
    pieces = []
    for rows in chunks:
        st = pair_stats(X, S2, window=window, min_pairs=min_pairs, targets=rows, joint=joint)
        if joint:   # each unordered pair once: keep partners j > a
            keep = (np.arange(L)[None, :] > rows[:, None])
            st.weight = st.weight * keep
            st.mask = st.mask & keep[None]
        tt = lambda a: torch.as_tensor(a, dtype=dt, device=dev)
        piece = dict(rows=torch.as_tensor(rows, device=dev), D=tt(st.D), m=tt(st.mask),
                     c=tt(np.maximum(st.count, 1)), w=tt(st.weight / (2 * st.tau2)), mu=tt(st.mu),
                     scale=float(np.sum(st.weight)))
        if pair_covariance and not joint:
            from ..moments import pair_precision
            piece["P"] = tt(pair_precision(st, S2, rows, ridge=ridge) / 2)
            piece["valid"] = tt(st.weight)
        pieces.append(piece)
    total_pairs = sum(p["scale"] for p in pieces) or 1.0
    sig_t = torch.as_tensor(sig, dtype=dt, device=dev)
    z0 = np.zeros((n, L)) if init is None else np.where(sig > 0, np.nan_to_num(init) / np.where(sig > 0, sig, 1), 0)
    z = torch.as_tensor(z0, dtype=dt, device=dev).clone().requires_grad_(True)

    def piece_loss(p):
        delta = sig_t * z
        da = delta[:, p["rows"]]
        if joint:
            Dd = (p["D"] + da[:, :, None] - delta[:, None, :]) * p["m"]
        else:
            Dd = (p["D"] + da[:, :, None]) * p["m"]
        mean = Dd.sum(0) / p["c"]
        v = (((Dd - mean) * p["m"]) ** 2).sum(0) / p["c"]
        if "P" in p:
            r = (v - p["mu"]) * p["valid"]
            return torch.einsum("ij,ijk,ik->", r, p["P"], r) / total_pairs
        return (p["w"] * (v - p["mu"]) ** 2).sum() / total_pairs

    def full_loss_backward():
        tot = 0.0
        for p in pieces:
            l = piece_loss(p)
            l.backward()
            tot += float(l.detach())
        return tot

    history = []
    if optimizer == "adam":
        opt = torch.optim.Adam([z], lr=lr)
        for it in range(max_iter):
            opt.zero_grad()
            history.append(full_loss_backward())
            opt.step()
            if it >= 50 and it % 25 == 0:
                old = history[-26]
                if old - history[-1] <= tol * max(abs(old), 1e-30):
                    break
            if verbose and it % 50 == 0:
                print(f"  adam iter {it}: loss {history[-1]:.6g}")
    elif optimizer == "sign":
        # sign descent: every correction moves by +-lr*sigma per step (the smooth-free
        # analogue of the original +-sigma/40 moves); the step halves whenever the loss rises.
        step = lr
        best = None
        for it in range(max_iter):
            if z.grad is not None:
                z.grad.zero_()
            l = full_loss_backward()
            history.append(l)
            with torch.no_grad():
                if best is not None and l > best[0]:
                    z.copy_(best[1])
                    step *= 0.5
                    if step < lr / 64:
                        break
                    continue
                best = (l, z.detach().clone())
                z -= step * torch.sign(z.grad)
    elif optimizer == "lbfgs":
        opt = torch.optim.LBFGS([z], lr=1.0, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-12, tolerance_change=1e-14)

        def closure():
            opt.zero_grad()
            l = full_loss_backward()
            history.append(l)
            return torch.tensor(l)
        opt.step(closure)
    else:
        raise ValueError(f"unknown optimizer {optimizer!r}")
    with torch.no_grad():
        delta = (sig_t * z).cpu().numpy().astype(float)
    delta[~ok] = 0.0
    return delta, {"iterations": len(history), "loss": history[-1] if history else math.nan,
                   "loss_history": history, "seconds": time.time() - t0, "device": str(dev),
                   "dtype": str(dt).replace("torch.", ""), "chunks": len(chunks)}
