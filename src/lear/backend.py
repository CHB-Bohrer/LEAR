"""Choosing where the computation runs (GPU or CPU).

The gradient-based solvers are written in PyTorch so the same code runs on an
NVIDIA GPU (CUDA), an Apple GPU (MPS) or the CPU. ``device="auto"`` picks the
first one available in that order. Without PyTorch installed, the NumPy solvers
(``greedy``, ``geb``) still work.
"""
from __future__ import annotations

from typing import Optional


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def resolve_device(device: Optional[str] = "auto"):
    """Return a ``torch.device``; ``"auto"`` prefers cuda, then mps, then cpu."""
    import torch

    if device is None or device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def default_dtype(device, dtype: Optional[str] = None):
    """float64 on CPU (exact, cheap), float32 on GPUs (fast; MPS has no float64).

    All solver inputs are differences between loci (hundreds of nm), never raw
    stage coordinates, so float32 keeps sub-0.01 nm precision.
    """
    import torch

    if dtype is not None:
        return getattr(torch, dtype) if isinstance(dtype, str) else dtype
    return torch.float64 if device.type == "cpu" else torch.float32


def describe() -> str:
    """One line saying what hardware LEAR will use."""
    if not torch_available():
        return "PyTorch not installed: NumPy solvers only (greedy, geb). pip install torch for GPU/gradient solvers."
    import torch

    dev = resolve_device("auto")
    if dev.type == "cuda":
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 2**30
        return f"CUDA GPU: {name} ({mem:.1f} GB), torch {torch.__version__}"
    if dev.type == "mps":
        return f"Apple GPU (MPS), torch {torch.__version__}"
    return f"CPU only (no GPU visible to torch {torch.__version__})"
