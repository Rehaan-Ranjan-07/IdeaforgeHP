"""New pre-processing (Restormer v2 -> MaDCoW-rect + Wallis -> DEM 2 height gate), 29 Nov 2026.

Steps, in this order (`--preprocess` of scripts/run_frame.py takes a comma list; `none` = the original pipeline):
  restormer  thermal_prep.ThermalPrep on the raw 320 x 256 sensor grid: day/night, devignette, destripe, Restormer.
  madcow     robust normalise 0.1-99.9 % -> MaDCoW-rect warp -> adaptive Wallis, then the MaDCoW frame is mapped back onto the
             raw sensor grid with the inverse of its own warp (nadir.py invert_map). The pipeline then flattens it with the
             RAW camera model as before: the geometry is unchanged, MaDCoW only supplies the pixel values (nadir.py's design).
  demgate    not a pixel step: the height above ground uses the DEM 2 rule h = alt - w * dz (ppt/maps/dem_gate.py, used in
             Locator.height_fn when Locator(dem_gate=True)). Handled by run_frame.py / Locator, not here.
Output of Preprocessor: uint16 on the raw grid when `madcow` ran (0 = no data), float32 otherwise.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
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


class Preprocessor:
    """One call per frame: Preprocessor(steps)(raw_uint16, meta_row) -> image for the unchanged pipeline."""

    def __init__(self, steps=("restormer", "madcow")):
        self.steps = tuple(steps)
        self.prep = None
        if "restormer" in self.steps:
            from .thermal_prep import ThermalPrep
            self.prep = ThermalPrep(str(HERE / "weights" / "camera_maps.npz"), str(HERE / "weights" / "restormer_thermal_merged.pth"))

    def __call__(self, raw, meta):
        x = raw
        if self.prep is not None:
            x, _ = self.prep(raw)                                   # float32, > 0
        if "madcow" not in self.steps:
            return x
        from .tirpp.enhance import adaptive_wallis, robust_normalize
        from .tirpp.geometry import Camera
        from .tirpp.madcow import MaDCoWWarper
        from .nadir_invert import invert_map
        xn, _, _ = robust_normalize(np.asarray(x, np.float32), None, 0.1, 99.9)
        W = MaDCoWWarper(Camera.from_metadata_row(meta), mode="rect")
        W.prepare(xn)
        out = W.undistort(xn)
        out, _ = adaptive_wallis(out, W.mask.copy())
        ix, iy, iv = invert_map(W.map_x, W.map_y, raw.shape[1], raw.shape[0])
        iv = iv & (cv2.remap((out > 0).astype(np.float32), ix, iy, cv2.INTER_LINEAR, borderValue=0) > 0.999)
        g = cv2.remap(np.ascontiguousarray(out, np.float32), ix, iy, cv2.INTER_LINEAR, borderValue=0)
        return np.where(iv, 1 + np.round(np.clip(g, 0, 1) * 65534), 0).astype(np.uint16)
