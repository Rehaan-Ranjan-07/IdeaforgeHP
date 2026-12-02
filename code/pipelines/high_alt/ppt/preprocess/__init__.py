"""Per-frame pre-processing of the high-altitude pipeline (the "new pre-processing", 29 Nov 2026): Restormer -> MaDCoW-rect + Wallis -> DEM height gate.

Steps, in this order (constants.json["preprocess"]; `none` = the original pipeline):
  restormer  ThermalPrep on the raw 320 x 256 sensor grid: day/night, devignette, destripe, Restormer.
  madcow     robust normalise 0.1-99.9 % -> MaDCoW-rect warp -> adaptive Wallis, then the MaDCoW frame is mapped back onto the raw sensor grid with
             the inverse of its own warp (nadir.invert_map). The pipeline then flattens it with the RAW camera model: the geometry is unchanged,
             MaDCoW only supplies the pixel values.
  demgate    not a pixel step: the height above ground uses the DEM 2 rule h = alt - w * dz (Locator(dem_gate=True), ppt/maps/dem_gate.py).
Output of Preprocessor: uint16 on the raw grid when `madcow` ran (0 = no data), float32 otherwise.

This is glue only. Everything it calls is the code the low-altitude pipeline already vendors, found and loaded the way uav_prep/prep_v2.py does it, but WITHOUT importing prep_v2: that module reads process-wide environment switches when it is
imported, and the low-altitude pipeline shares the process, so nothing here may depend on its state.
  ThermalPrep + Restormer     third_party/newprep/thermal/thermal_prep.py (the checkpoint is read by that vendored loader; this glue passes no loader options)
  invert_map                  third_party/newprep/nadir.py, loaded by path as prep_v2 does (the source package's nadir_invert.py is the same two functions)
  robust_normalize, adaptive_wallis, Camera, MaDCoWWarper    third_party/newprep/tirpp (appended to sys.path, as prep_v2 does)
Nothing is kept between frames: the ThermalPrep object holds weights and fixed maps only, the MaDCoW warper is built per frame.
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

from common import config
from uav_prep.newprep_dem import NEWPREP, load_vendored

STEPS = ("restormer", "madcow", "demgate")
# nadir.invert_map keeps a sensor pixel only if the map's round trip lands within `tol` pixels. Its default, 0.01 px, is below what
# cv2.remap's fixed-point interpolation (1/32-pixel steps) reaches with OpenCV 4.10, the version in our images: measured on the Orin on three
# development frames, 0.01 px kept 25 % of the sensor (the rest became no-data), 0.05 px keeps 98 %. The low-altitude preprocessing uses the
# same tolerance for the same reason (uav_prep/prep_v2.py INVERT_TOL_PX; a test keeps the two equal). 0.05 px is a few cm of ground.
INVERT_TOL_PX = 0.05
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

    def __init__(self, steps=("restormer", "madcow"), thermal_ckpt=None):
        self.steps = tuple(steps)
        self.prep = None
        self._tirpp = None
        self._invert_map = None
        if "restormer" in self.steps:
            thermal = os.path.join(NEWPREP, "thermal")
            ck = thermal_ckpt or os.path.join(config.MODELS, "thermal", "restormer_thermal_merged.pth")
            if not os.path.exists(ck):
                raise FileNotFoundError(f"the Restormer weights {ck} are not there (they are not in git)")
            if thermal not in sys.path:
                sys.path.append(thermal)
            from thermal_prep import ThermalPrep                   # the vendored loader, unchanged: it decides how the checkpoint is read
            self.prep = ThermalPrep(os.path.join(thermal, "camera_maps.npz"), ck)
        if "madcow" in self.steps:
            if NEWPREP not in sys.path:
                sys.path.append(NEWPREP)                           # append: never shadow anything that is already importable
            from tirpp.enhance import adaptive_wallis, robust_normalize
            from tirpp.geometry import Camera
            from tirpp.madcow import MaDCoWWarper
            self._tirpp = (adaptive_wallis, robust_normalize, Camera, MaDCoWWarper)
            self._invert_map = load_vendored("newprep_nadir", "nadir.py").invert_map

    def __call__(self, raw, meta):
        return self.warp(self.restore(raw), raw.shape, meta)

    def restore(self, raw):
        """First half, on the GPU: ThermalPrep (day/night, devignette, destripe, Restormer). The raw frame itself when the step is off."""
        if self.prep is None:
            return raw
        x, _ = self.prep(raw)                                       # float32, > 0
        return x

    def warp(self, x, raw_shape, meta):
        """Second half, on the CPU only: MaDCoW + Wallis, mapped back onto the raw sensor grid (raw_shape = the raw frame's shape). x = restore()'s
        result, returned as it is when the step is off. It touches neither the GPU nor the map, so serving runs it in a thread next to the map
        side of the coarse search (localizer.py); restore() then warp() is exactly __call__."""
        if "madcow" not in self.steps:
            return x
        adaptive_wallis, robust_normalize, Camera, MaDCoWWarper = self._tirpp
        xn, _, _ = robust_normalize(np.asarray(x, np.float32), None, 0.1, 99.9)
        W = MaDCoWWarper(Camera.from_metadata_row(meta), mode="rect")
        W.prepare(xn)
        out = W.undistort(xn)
        out, _ = adaptive_wallis(out, W.mask.copy())
        ix, iy, iv = self._invert_map(W.map_x, W.map_y, int(raw_shape[1]), int(raw_shape[0]), tol=INVERT_TOL_PX)
        iv = iv & (cv2.remap((out > 0).astype(np.float32), ix, iy, cv2.INTER_LINEAR, borderValue=0) > 0.999)
        g = cv2.remap(np.ascontiguousarray(out, np.float32), ix, iy, cv2.INTER_LINEAR, borderValue=0)
        return np.where(iv, 1 + np.round(np.clip(g, 0, 1) * 65534), 0).astype(np.uint16)
