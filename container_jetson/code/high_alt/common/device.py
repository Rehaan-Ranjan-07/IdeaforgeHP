"""Compute device for the torch parts of the pipeline (GPU features, FFT search, learned matchers)."""
from __future__ import annotations

_DEVICE = None


def device():
    """'cuda' when a GPU is available (set PPT_DEVICE=cpu to force CPU)."""
    global _DEVICE
    if _DEVICE is None:
        import os
        import torch
        want = os.environ.get("PPT_DEVICE", "auto")
        _DEVICE = "cuda" if (want != "cpu" and torch.cuda.is_available()) else "cpu"
    return _DEVICE
