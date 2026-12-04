"""New pre-processing (Restormer v2 -> MaDCoW-rect + Wallis -> DEM 2 height gate), 29 Nov 2026.

Steps, in this order (`--preprocess` of scripts/run_frame.py takes a comma list; `none` = the original pipeline):
  restormer  thermal_prep.ThermalPrep on the raw 320 x 256 sensor grid: day/night, devignette, destripe, Restormer.
  madcow     robust normalise 0.1-99.9 % -> MaDCoW-rect warp -> adaptive Wallis, then the MaDCoW frame is mapped back onto the
             raw sensor grid with the inverse of its own warp (nadir.py invert_map). The pipeline then flattens it with the
             RAW camera model as before: the geometry is unchanged, MaDCoW only supplies the pixel values (nadir.py's design).
  demgate    not a pixel step: the height above ground uses the DEM 2 rule h = alt - w * dz (ppt/maps/dem_gate.py, used in
             Locator.height_fn when Locator(dem_gate=True)). Handled by run_frame.py / Locator, not here.
Output of Preprocessor: uint16 on the raw grid when `madcow` ran (0 = no data), float32 otherwise.

Weights (Restormer checkpoint + vignetting maps, needed only by `restormer`): Preprocessor(steps, weights_dir=None);
None resolves to $HIGH_ALT_WEIGHTS if set, else /data/models/high_alt/weights (container), else the repo copy
<container_jetson>/models/high_alt/weights (local development). See resolve_weights_dir().

Ported from code_v7_fast/code/ppt/preprocess/ (frame pre-processing) and ppt/photo/ (camera model, flattening,
pose refinement).
Version 7.0.0 (2026-12-04). Target: Python 3.10, torch 2.8.0, numpy 1.26.4, OpenCV 4.10.0.84, scipy 1.15.3.
Changes against v7: weights_dir / resolve_weights_dir() (v7 read ppt/preprocess/weights/); every bilinear / bicubic
cv2.remap of this package goes through cv_compat.remap, which gives OpenCV 5's exact-coordinate results on OpenCV 4.10
(4.10 rounds map coordinates to 1/32 px; with it invert_map kept only ~25 % of the frame valid instead of ~98 %).
"""
from __future__ import annotations

__version__ = "7.0.0"

import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHT_FILES = ("camera_maps.npz", "restormer_thermal_merged.pth")
WEIGHTS_ENV = "HIGH_ALT_WEIGHTS"
CONTAINER_WEIGHTS = Path("/data/models/high_alt/weights")
REPO_WEIGHTS = HERE.parents[2] / "models" / "high_alt" / "weights"     # <container_jetson>/models/high_alt/weights
STEPS = ("restormer", "madcow", "demgate")
DEFAULT_STEPS = "restormer,madcow,demgate"


def parse_steps(s: str):
    s = (s or "").strip().lower()
    if s in ("", "none", "off"):
        return ()
    steps = tuple(x.strip() for x in s.split(",") if x.strip())
    bad = [x for x in steps if x not in STEPS]
    if bad:
        raise ValueError(f"unknown preprocessing step(s) {bad}; choose from {STEPS} or 'none'")
    return steps


def resolve_weights_dir(weights_dir=None) -> Path:
    """Folder holding WEIGHT_FILES. An explicit weights_dir is used as given; None tries $HIGH_ALT_WEIGHTS alone when it
    is set, otherwise /data/models/high_alt/weights, then the repo copy (first folder holding both files wins).
    Raises FileNotFoundError naming every file path tried."""
    if weights_dir is not None:
        cands = [Path(weights_dir)]
    elif os.environ.get(WEIGHTS_ENV):
        cands = [Path(os.environ[WEIGHTS_ENV])]
    else:
        cands = [CONTAINER_WEIGHTS, REPO_WEIGHTS]
    for d in cands:
        if all((d / f).is_file() for f in WEIGHT_FILES):
            return d
    tried = [str(d / f) for d in cands for f in WEIGHT_FILES]
    raise FileNotFoundError("high_alt pre-processing weights not found; need " + ", ".join(WEIGHT_FILES)
                            + " in one folder (weights_dir=, $" + WEIGHTS_ENV + ", " + str(CONTAINER_WEIGHTS)
                            + " or the repo copy). Tried: " + "; ".join(tried))


class Preprocessor:
    """One call per frame: Preprocessor(steps, weights_dir=None)(raw_uint16, meta_row) -> image for the unchanged pipeline.
    weights_dir: see resolve_weights_dir(); only looked up when `restormer` is among the steps (else self.weights_dir is None)."""

    def __init__(self, steps=("restormer", "madcow"), weights_dir=None):
        self.steps = tuple(steps)
        self.prep = None
        self.weights_dir = None
        if "restormer" in self.steps:
            from high_alt.image_proc.thermal_prep import ThermalPrep
            self.weights_dir = resolve_weights_dir(weights_dir)
            self.prep = ThermalPrep(str(self.weights_dir / "camera_maps.npz"), str(self.weights_dir / "restormer_thermal_merged.pth"))

    def __call__(self, raw, meta):
        x = raw
        if self.prep is not None:
            x, _ = self.prep(raw)                                   # float32, > 0
        if "madcow" not in self.steps:
            return x
        from high_alt.image_proc.tirpp.enhance import adaptive_wallis, robust_normalize
        from high_alt.image_proc.tirpp.geometry import Camera
        from high_alt.image_proc.tirpp.madcow import MaDCoWWarper
        from high_alt.image_proc.nadir_invert import invert_map
        from high_alt.image_proc.cv_compat import remap
        xn, _, _ = robust_normalize(np.asarray(x, np.float32), None, 0.1, 99.9)
        W = MaDCoWWarper(Camera.from_metadata_row(meta), mode="rect")
        W.prepare(xn)
        out = W.undistort(xn)
        out, _ = adaptive_wallis(out, W.mask.copy())
        ix, iy, iv = invert_map(W.map_x, W.map_y, raw.shape[1], raw.shape[0])
        iv = iv & (remap((out > 0).astype(np.float32), ix, iy, cv2.INTER_LINEAR, borderValue=0) > 0.999)
        g = remap(np.ascontiguousarray(out, np.float32), ix, iy, cv2.INTER_LINEAR, borderValue=0)
        return np.where(iv, 1 + np.round(np.clip(g, 0, 1) * 65534), 0).astype(np.uint16)
