"""Select the compute device for the torch parts of the pipeline."""
from __future__ import annotations

_DEVICE = None


def device():
    """Return 'cuda' if a GPU is available, else 'cpu'; PPT_DEVICE=cpu forces it."""
    global _DEVICE
    if _DEVICE is None:
        import os
        import torch
        want = os.environ.get("PPT_DEVICE", "auto")
        _DEVICE = "cuda" if (want != "cpu" and torch.cuda.is_available()) else "cpu"
    return _DEVICE
