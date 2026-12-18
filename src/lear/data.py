"""Loading, holding and saving chromatin traces.

A data set is a set of *traces* (one per cell / allele), each holding the
position of the same ordered list of *loci* (genomic segments) along one or more
spatial *dimensions*. Missing localizations are NaN.

Arrays use the shape ``(n_traces, n_loci, n_dims)`` and units of nanometres.
The per-localization uncertainty ``sigma`` has the same shape (one standard
deviation per coordinate of every localization).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np

ArrayLike = Union[np.ndarray, float, Sequence[float]]

DIM_NAMES = ("x", "y", "z")


@dataclass
class Traces:
    """Positions of ``n_loci`` loci in ``n_traces`` traces.

    Attributes
    ----------
    positions : (n_traces, n_loci, n_dims) float array, nm, NaN = missing.
    sigma     : same shape, per-localization standard deviation of the
                localization error (nm). NaN where the position is missing.
    trace_ids : labels of the traces (e.g. the original file numbers).
    dims      : names of the dimensions, e.g. ("x",) or ("x", "y", "z").
    """

    positions: np.ndarray
    sigma: Optional[np.ndarray] = None
    trace_ids: Optional[np.ndarray] = None
    dims: tuple = field(default=("x",))

    def __post_init__(self):
        p = np.asarray(self.positions, dtype=float)
        if p.ndim == 2:
            p = p[:, :, None]
        if p.ndim != 3:
            raise ValueError("positions must have shape (n_traces, n_loci[, n_dims])")
        self.positions = p
        if self.trace_ids is None:
            self.trace_ids = np.arange(1, p.shape[0] + 1)
        if len(self.dims) != p.shape[2]:
            self.dims = DIM_NAMES[: p.shape[2]] if p.shape[2] <= 3 else tuple(f"d{i}" for i in range(p.shape[2]))
        if self.sigma is not None:
            self.sigma = broadcast_sigma(self.sigma, p)

    # ------------------------------------------------------------------ shape
    @property
    def n_traces(self) -> int:
        return self.positions.shape[0]

    @property
    def n_loci(self) -> int:
        return self.positions.shape[1]

    @property
    def n_dims(self) -> int:
        return self.positions.shape[2]

    @property
    def observed(self) -> np.ndarray:
        """(n_traces, n_loci) bool: True where the locus was localized."""
        return ~np.isnan(self.positions).any(axis=2)

    def with_sigma(self, sigma: ArrayLike) -> "Traces":
        return Traces(self.positions, broadcast_sigma(sigma, self.positions), self.trace_ids, self.dims)

    def copy(self) -> "Traces":
        return Traces(self.positions.copy(), None if self.sigma is None else self.sigma.copy(),
                      self.trace_ids.copy(), self.dims)

    def subset(self, traces=None, loci=None) -> "Traces":
        t = slice(None) if traces is None else traces
        l = slice(None) if loci is None else loci
        s = None if self.sigma is None else self.sigma[t][:, l]
        return Traces(self.positions[t][:, l], s, self.trace_ids[t], self.dims)

    def __repr__(self):
        frac = self.observed.mean() if self.positions.size else 0
        return (f"Traces({self.n_traces} traces x {self.n_loci} loci x {self.n_dims} dims "
                f"{''.join(self.dims)}, {100*frac:.0f}% localized, "
                f"sigma={'none' if self.sigma is None else f'median {np.nanmedian(self.sigma):.1f} nm'})")


def broadcast_sigma(sigma: ArrayLike, positions: np.ndarray) -> np.ndarray:
    """Expand a localization-error specification to one value per coordinate.

    Accepts a scalar (same error everywhere), a vector of length ``n_dims``
    (per dimension), a vector of length ``n_loci`` (per locus), an
    ``(n_traces, n_loci)`` array (per localization, same in every dimension),
    or a full ``(n_traces, n_loci, n_dims)`` array (per localization and
    dimension).
    """
    p = positions if positions.ndim == 3 else positions[:, :, None]
    n, l, d = p.shape
    s = np.asarray(sigma, dtype=float)
    if s.ndim == 0:
        out = np.full((n, l, d), float(s))
    elif s.ndim == 1 and s.shape[0] == d and d != l:
        out = np.broadcast_to(s[None, None, :], (n, l, d)).copy()
    elif s.ndim == 1 and s.shape[0] == l:
        out = np.broadcast_to(s[None, :, None], (n, l, d)).copy()
    elif s.ndim == 2 and s.shape == (n, l):
        out = np.broadcast_to(s[:, :, None], (n, l, d)).copy()
    elif s.ndim == 3 and s.shape == (n, l, d):
        out = s.copy()
    else:
        raise ValueError(f"cannot match sigma of shape {s.shape} to positions of shape {(n, l, d)}")
    if np.any(out[~np.isnan(p)] <= 0):
        raise ValueError("sigma must be positive for every localized coordinate")
    out[np.isnan(p)] = np.nan
    return out


# ---------------------------------------------------------------------------- loading
def _numbered_files(folder: Path):
    files = []
    for f in folder.iterdir():
        m = re.fullmatch(r"(\d+)\.npy", f.name)
        if m:
            files.append((int(m.group(1)), f))
    files.sort()
    return files


def load_npy_folder(folders: Union[str, Path, Sequence[Union[str, Path]]], n_loci: Optional[int] = None,
                    sigma_folders: Optional[Sequence[Union[str, Path]]] = None,
                    start: int = 0, stop: Optional[int] = None) -> Traces:
    """Load the original LEAR layout: one folder per dimension, one ``<k>.npy``
    per trace (numbered from 1), each a 1-D array of positions over loci.

    ``folders`` is one folder (1-D data) or a list of folders, one per dimension
    (e.g. ``["X/", "Y/", "Z/"]``). Files that are not plain numbers (for example
    the ``dataNoise_store...`` outputs of the original script) are ignored.
    ``sigma_folders`` optionally gives per-localization uncertainties in the same
    layout. ``start``/``stop`` select a range of traces (0-based, like the
    original ``sizerstart``/``sizerend``).
    """
    if isinstance(folders, (str, Path)):
        folders = [folders]
    folders = [Path(f) for f in folders]
    per_dim, ids = [], None
    for f in folders:
        files = _numbered_files(f)
        if not files:
            raise FileNotFoundError(f"no numbered .npy traces found in {f}")
        files = files[start:stop]
        k = [i for i, _ in files]
        if ids is None:
            ids = k
        elif k != ids:
            raise ValueError(f"trace numbers in {f} do not match those in {folders[0]}")
        arrs = [np.atleast_1d(np.load(p)).astype(float) for _, p in files]
        L = n_loci or max(len(a) for a in arrs)
        X = np.full((len(arrs), L), np.nan)
        for i, a in enumerate(arrs):
            X[i, : min(L, len(a))] = a[:L]
        per_dim.append(X)
    pos = np.stack(per_dim, axis=2)
    sig = None
    if sigma_folders is not None:
        sig = load_npy_folder(sigma_folders, n_loci=pos.shape[1], start=start, stop=stop).positions
    dims = DIM_NAMES[: len(folders)] if len(folders) <= 3 else None
    return Traces(pos, sig, np.array(ids), dims or tuple(f"d{i}" for i in range(len(folders))))


def save_npy_folder(traces: Traces, folders: Union[str, Path, Sequence[Union[str, Path]]]):
    """Write traces back in the original layout (one folder per dimension)."""
    if isinstance(folders, (str, Path)):
        folders = [folders]
    if len(folders) != traces.n_dims:
        raise ValueError("give one output folder per dimension")
    for d, f in enumerate(folders):
        f = Path(f)
        f.mkdir(parents=True, exist_ok=True)
        for i, tid in enumerate(traces.trace_ids):
            np.save(f / f"{int(tid)}.npy", traces.positions[i, :, d])


def load_table(path: Union[str, Path], trace_col: str = "trace", locus_col: str = "locus",
               dims: Sequence[str] = ("x", "y", "z"), sigma_cols: Optional[Sequence[str]] = None,
               sep: Optional[str] = None) -> Traces:
    """Load a long-format table (CSV/TSV, one row per localization).

    Needs a trace id column, a locus column (integer index or label; loci are
    ordered by their sorted value) and one column per dimension. Dimensions not
    present in the file are skipped. Per-localization uncertainties can be given
    with ``sigma_cols`` (e.g. ``["sigma_x", "sigma_y", "sigma_z"]``) or a single
    ``"sigma"`` column used for every dimension; if omitted, columns named
    ``sigma_<dim>`` or ``sigma`` are picked up automatically.
    This also reads the 4DN FOF-CT style ``Trace_ID, Region_ID, X, Y, Z`` once the
    column names are given.
    """
    import pandas as pd

    path = Path(path)
    if sep is None:
        sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    df = pd.read_csv(path, sep=sep, comment="#")
    dims = [d for d in dims if d in df.columns]
    if not dims:
        raise ValueError(f"none of the dimension columns found; columns are {list(df.columns)}")
    traces = np.array(sorted(df[trace_col].unique(), key=lambda v: (str(type(v)), v)))
    loci = np.array(sorted(df[locus_col].unique(), key=lambda v: (str(type(v)), v)))
    ti = {v: i for i, v in enumerate(traces)}
    li = {v: i for i, v in enumerate(loci)}
    r = df[trace_col].map(ti).to_numpy()
    c = df[locus_col].map(li).to_numpy()
    pos = np.full((len(traces), len(loci), len(dims)), np.nan)
    for d, name in enumerate(dims):
        pos[r, c, d] = df[name].to_numpy(dtype=float)
    if sigma_cols is None:
        if all(f"sigma_{d}" in df.columns for d in dims):
            sigma_cols = [f"sigma_{d}" for d in dims]
        elif "sigma" in df.columns:
            sigma_cols = ["sigma"]
    sig = None
    if sigma_cols:
        sig = np.full_like(pos, np.nan)
        for d in range(len(dims)):
            col = sigma_cols[d] if len(sigma_cols) == len(dims) else sigma_cols[0]
            sig[r, c, d] = df[col].to_numpy(dtype=float)
    return Traces(pos, sig, traces, tuple(dims))


def to_table(traces: Traces, path: Optional[Union[str, Path]] = None):
    """Long-format DataFrame (and optional CSV) with one row per localization."""
    import pandas as pd

    obs = traces.observed
    t, l = np.nonzero(obs)
    data = {"trace": traces.trace_ids[t], "locus": l}
    for d, name in enumerate(traces.dims):
        data[name] = traces.positions[t, l, d]
    if traces.sigma is not None:
        for d, name in enumerate(traces.dims):
            data[f"sigma_{name}"] = traces.sigma[t, l, d]
    df = pd.DataFrame(data)
    if path is not None:
        df.to_csv(path, index=False)
    return df


def load_example(name: str = "huang2021_x_sigma100"):
    """The example data shipped with LEAR.

    Returns ``(observed, truth, info)``: two :class:`Traces` (1390 traces x 42
    loci, x only) and a dict with the original script's corrected positions
    (``info['lear_original']``) and the simulated error (``info['sigma']`` = 100 nm).
    The truth is a set of real traces (Huang et al. 2021, 5 kb resolution) and the
    observed data add Gaussian localization error of 100 nm to them.
    """
    here = Path(__file__).resolve()
    candidates = [here.parent / "examples" / f"{name}.npz", here.parents[2] / "examples" / f"{name}.npz"]
    for c in candidates:
        if c.exists():
            z = np.load(c)
            sig = float(z["sigma"])
            obs = Traces(z["observed"], sig)
            truth = Traces(z["truth"])
            return obs, truth, {"lear_original": Traces(z["lear_original"]), "sigma": sig}
    raise FileNotFoundError(f"example {name} not found (looked in {[str(c) for c in candidates]})")
