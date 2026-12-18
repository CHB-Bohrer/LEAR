"""LEAR: Localization Error Reduction for multi-loci (chromatin tracing) microscopy.

Quick start::

    import lear
    traces = lear.load_npy_folder("Trajectories_Error_X_129_N100nm/")
    result = lear.correct(traces, sigma=100)          # nm; scalar or per localization
    lear.save_npy_folder(result.corrected, "Corrected_X/")

See ``lear.correct`` for the solvers ("sign" default, "greedy" = original
search, "adam", "lbfgs", "joint", "geb") and ``lear.backend.describe()`` for GPU status.
"""
from .data import Traces, broadcast_sigma, load_example, load_npy_folder, load_table, save_npy_folder, to_table
from .correct import METHODS, Result, correct
from .metrics import contact_frequency, evaluate, localization_error
from .simulate import add_noise, simulate
from .uncertainty import estimate_sigma, sigma_from_photons, sigma_upper_bound
from . import backend

__version__ = "1.0.0"

__all__ = ["Traces", "broadcast_sigma", "load_example", "load_npy_folder", "load_table", "save_npy_folder",
           "to_table", "METHODS", "Result", "correct", "contact_frequency", "evaluate", "localization_error",
           "add_noise", "simulate", "estimate_sigma", "sigma_from_photons", "sigma_upper_bound", "backend"]
