"""Stage-2 matcher plug-ins for q05_stage2.

A matcher is a module in this folder (or any .py path) defining

    class Matcher:
        def __init__(self, device="cuda"): ...                # load the model once
        def match(self, q, s, q_mask=None) -> dict: ...       # one (query, satellite crop) pair

Inputs:
    q       the north-up UAV frame, uint8 grey (H, W)
    s       the satellite crop, uint8 RGB (Hs, Ws, 3), north-up at q's m/px and larger than q
    q_mask  bool (H, W), True where the frame is real ground, or None
Return one of:
    {"pts_q": (N, 2), "pts_s": (N, 2), "conf": (N,) optional}   point matches in pixel (x, y); q05 fits the
                                                                homography with MAGSAC
    {"H": 3x3, "score": float}                                  a direct query -> crop transform
Extra keys in the dict are kept in the results.

q is already north-up and nadir-rectified, so the residual transform is close to a translation.
Each model needs its own environment; REPOS and WEIGHTS (SAMF_MATCHER_REPOS / SAMF_MATCHER_WEIGHTS)
locate the checkouts and checkpoints.

Licences: MINIMA, XoFTR, LightGlue and EfficientLoFTR (up to ffd4a46) are Apache-2.0. SuperPoint
(Magic Leap, non-commercial) and MASt3R (CC BY-NC-SA 4.0) are not vendored.
"""
import importlib
import importlib.util
import os
from pathlib import Path

REPOS = Path(os.environ.get("SAMF_MATCHER_REPOS", "<set SAMF_MATCHER_REPOS>"))
WEIGHTS = Path(os.environ.get("SAMF_MATCHER_WEIGHTS", "<set SAMF_MATCHER_WEIGHTS>"))


def load(name, device="cuda", **kw):
    """Load a matcher by module name in this folder or by .py path."""
    p = Path(name)
    if p.suffix == ".py" and p.exists():
        spec = importlib.util.spec_from_file_location(p.stem, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(f"{__name__}.{name}")
    return mod.Matcher(device=device, **kw)
