# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/geoloc/matchers/__init__.py; unchanged apart from this line.
"""Stage-2 matcher plug-ins for eval/q05_stage2.py.

A matcher is a module in this folder (or any .py path) that defines

    class Matcher:
        def __init__(self, device="cuda"): ...                # load the model once
        def match(self, q, s, q_mask=None) -> dict: ...       # one (query, satellite crop) pair

Inputs:
    q       the north-up UAV frame, uint8 grey (H, W)
    s       the satellite crop, uint8 RGB (Hs, Ws, 3), cut north-up at the
            same m/px as q and larger, so q lies somewhere inside it
    q_mask  bool (H, W), True where the frame is real ground (nadir.py
            leaves black corners), or None
Return one of:
    {"pts_q": (N, 2), "pts_s": (N, 2), "conf": (N,) optional}   point matches in pixel (x, y); q05 fits the
                                                                homography with MAGSAC
    {"H": 3x3, "score": float}                                  a direct query -> crop transform
Anything else in the dict is kept in the results (timings, keypoint counts, ...).

The interface is new_pipeline's (pipeline_a/matchers/), so an adapter
written for its stage2_bench.py works here unchanged. The one difference is
that q is already north-up and nadir-rectified, so the crop only has to be
cut north-up: no yaw rotation, and the residual transform is close to a
translation.

Each model needs its own environment (repo, weights, torch version); q05
runs in that environment and only needs numpy, opencv-python and rasterio
on top. REPOS and WEIGHTS below say where the checkouts and checkpoints
are; override with SAMF_MATCHER_REPOS / SAMF_MATCHER_WEIGHTS.

Licences: MINIMA code and weights, XoFTR, LightGlue and EfficientLoFTR (up
to ffd4a46) are Apache-2.0. SuperPoint, which minima_splg uses, is under
Magic Leap's non-commercial licence, and MASt3R is CC BY-NC-SA 4.0; neither
is vendored here.
"""
import importlib
import importlib.util
import os
from pathlib import Path

REPOS = Path(os.environ.get("SAMF_MATCHER_REPOS", "<set SAMF_MATCHER_REPOS>"))
WEIGHTS = Path(os.environ.get("SAMF_MATCHER_WEIGHTS", "<set SAMF_MATCHER_WEIGHTS>"))


def load(name, device="cuda", **kw):
    """name: a module in this folder (sift, minima_eloftr, ...) or a path to
    a .py file defining class Matcher."""
    p = Path(name)
    if p.suffix == ".py" and p.exists():
        spec = importlib.util.spec_from_file_location(p.stem, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(f"{__name__}.{name}")
    return mod.Matcher(device=device, **kw)
