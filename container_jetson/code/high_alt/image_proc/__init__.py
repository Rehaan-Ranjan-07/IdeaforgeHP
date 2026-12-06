"""Preprocess a thermal frame: Restormer -> MaDCoW-rect + Wallis -> CLAHE, or MaDCoW + Wallis -> Restormer -> CLAHE from 500 m.

The DEM height gate is listed as a step name only; it changes no pixels.

Steps (comma list; 'none' = original pipeline):
  restormer  thermal_prep.ThermalPrep on the raw 320 x 256 sensor grid: day/night, devignette, destripe, Restormer.
  madcow     robust normalise 0.1-99.9 % -> MaDCoW-rect warp -> adaptive Wallis (always, part of the MaDCoW step) -> [Restormer when alt >= 500 m]
             -> CLAHE (10.0.0; HIGH_ALT_CONTRAST=wallis drops it), then mapped back onto the raw sensor grid
             with the inverse of its own warp (nadir_invert.invert_map). The pipeline still flattens with the raw camera
             model; MaDCoW only supplies pixel values.
  demgate    not a pixel step: height above ground h = alt - w * dz (map_prep/dem_gate.py), applied by the Locator.
Output: uint16 on the raw grid when `madcow` ran (0 = no-data), float32 otherwise.

Altitude-switched order (alt_threshold, default 500 m; code_v9_prepalt):
  alt <  alt_threshold: sensor fix -> Restormer -> MaDCoW + Wallis -> [CLAHE]
  alt >= alt_threshold: sensor fix -> MaDCoW + Wallis -> Restormer (with the warp's validity mask) -> [CLAHE]
Both Wallis and CLAHE run: Wallis with MaDCoW, CLAHE last (default, HIGH_ALT_CONTRAST=clahe; 10.0.0, as low_alt 3.0.0).
This 500 m switch is separate from the router's split (altitude_router.py sends frames from 750 m upwards here).
Sensor fix = devignette + destripe, always on the raw 320 x 256 grid. With alt_threshold=None or 0 every frame takes
the old order, as does a frame whose metadata has no usable `alt`.

Weights folder: explicit argument, else $HIGH_ALT_WEIGHTS, else /data/models/high_alt/weights, else the repo copy
(resolve_weights_dir).
Every bilinear or bicubic cv2.remap here goes through cv_compat.remap, which gives OpenCV 5 coordinate exactness on
4.10; the 1/32 px rounding of 4.10 left only ~25 % of the frame valid after invert_map instead of ~98 %.
MaDCoW implementation: $HIGH_ALT_MADCOW, read when the Preprocessor is built. "numpy" (default) = tirpp/madcow_np.py,
torch-free and bit-identical to the torch build on the Jetson; "torch" = tirpp/madcow.py (the 7.0.0 code, not used in
evaluation).
"""
from __future__ import annotations

__version__ = "10.0.0"
import os as _os
CONTRAST = _os.environ.get("HIGH_ALT_CONTRAST", "clahe").strip().lower()   # clahe (default: Wallis with MaDCoW, CLAHE last, 10.0.0) | wallis (Wallis only, 8.0.0)
if CONTRAST not in ("clahe", "wallis"):
    raise ValueError(f"HIGH_ALT_CONTRAST={CONTRAST!r}: expected clahe or wallis")

import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHT_FILES = ("camera_maps.npz", "restormer_thermal_merged.pth")
WEIGHTS_ENV = "HIGH_ALT_WEIGHTS"
CONTAINER_WEIGHTS = Path("/data/models/high_alt/weights")
REPO_WEIGHTS = HERE.parents[2] / "models" / "high_alt" / "weights"
STEPS = ("restormer", "madcow", "demgate")
MADCOW_ENV = "HIGH_ALT_MADCOW"
MADCOW_IMPLS = ("numpy", "torch")
DEFAULT_STEPS = "restormer,madcow,demgate"


def parse_steps(s: str):
    """Parse a comma list of STEPS into a tuple; '', 'none' or 'off' gives (). Raises ValueError for an unknown step."""
    s = (s or "").strip().lower()
    if s in ("", "none", "off"):
        return ()
    steps = tuple(x.strip() for x in s.split(",") if x.strip())
    bad = [x for x in steps if x not in STEPS]
    if bad:
        raise ValueError(f"unknown preprocessing step(s) {bad}; choose from {STEPS} or 'none'")
    return steps


def madcow_impl() -> str:
    """Return $HIGH_ALT_MADCOW: "numpy" (default, tirpp/madcow_np.py) or "torch" (tirpp/madcow.py); raise on any other value."""
    v = os.environ.get(MADCOW_ENV, "numpy").strip().lower()
    if v not in MADCOW_IMPLS:
        raise ValueError(f"{MADCOW_ENV}={v!r}: expected one of {MADCOW_IMPLS}")
    return v


def resolve_weights_dir(weights_dir=None) -> Path:
    """Return the folder that holds WEIGHT_FILES.

    Candidates: the explicit weights_dir, else $HIGH_ALT_WEIGHTS alone if set, else the container copy, then the repo
    copy. Raises FileNotFoundError listing every path tried.
    """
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
    """Apply the per-frame preprocessing: Preprocessor(steps, weights_dir)(raw_uint16, meta_row).

    Weights are resolved only when `restormer` is among the steps.
    """

    def __init__(self, steps=("restormer", "madcow"), weights_dir=None, alt_threshold=500.0, high_sensor_fix=True):
        self.steps = tuple(steps)
        self.alt_threshold = float(alt_threshold) if alt_threshold else None
        self.high_sensor_fix = bool(high_sensor_fix)
        self.prep = None
        self.weights_dir = None
        self.madcow_impl = madcow_impl() if "madcow" in self.steps else None
        if "restormer" in self.steps:
            from high_alt.image_proc.thermal_prep import ThermalPrep
            self.weights_dir = resolve_weights_dir(weights_dir)
            self.prep = ThermalPrep(str(self.weights_dir / "camera_maps.npz"), str(self.weights_dir / "restormer_thermal_merged.pth"))

    def _high(self, meta):
        """Return True when this frame takes the warp-first order (requires both Restormer and MaDCoW in the steps)."""
        if self.alt_threshold is None or self.prep is None or "madcow" not in self.steps:
            return False
        try:
            return float(meta["alt"]) >= self.alt_threshold
        except (KeyError, TypeError, ValueError):
            return False

    def __call__(self, raw, meta):
        high = self._high(meta)
        x = raw
        if self.prep is not None and not high:
            x, _ = self.prep(raw)
        if "madcow" not in self.steps:
            return x
        from high_alt.image_proc.tirpp.enhance import adaptive_wallis, clahe, robust_normalize
        from high_alt.image_proc.tirpp.geometry import Camera
        if self.madcow_impl == "torch":
            from high_alt.image_proc.tirpp.madcow import MaDCoWWarper
        else:
            from high_alt.image_proc.tirpp.madcow_np import MaDCoWWarper
        from high_alt.image_proc.nadir_invert import invert_map
        from high_alt.image_proc.cv_compat import remap
        if high:                                    # Warp-first order: sensor fix only, Restormer after the warp
            x = np.asarray(raw, np.float32)
            if x.ndim == 3:
                x = x[..., 0]
            if self.high_sensor_fix:
                dn, _ = self.prep.day_night(x)
                x = self.prep.destripe(self.prep.devignette(x, dn))
        xn, _, _ = robust_normalize(np.asarray(x, np.float32), None, 0.1, 99.9)
        W = MaDCoWWarper(Camera.from_metadata_row(meta), mode="rect")
        W.prepare(xn)
        out = W.undistort(xn)
        out, _ = adaptive_wallis(out, W.mask.copy())      # Wallis is part of the MaDCoW step: always, directly after the warp
        out[~W.mask] = 0
        if high:
            mask = W.mask.copy()
            out = np.clip(self.prep.restore(out, valid=mask), 0, 1).astype(np.float32)   # Restormer also cleans up warp artefacts
            out[~mask] = 0
        if CONTRAST == "clahe":                     # 10.0.0: CLAHE last at every altitude (clip 2.0, 8 x 8, blend 1.0), as low_alt 3.0.0
            out, _ = clahe(out, W.mask.copy(), clip=2.0, tiles=8, blend=1.0)
        from high_alt.image_proc.map_recover import maps_or_recover      # 8.1.0: DIS fallback when MaDCoW's map is unusable
        mx, my, self.last_map_source = maps_or_recover(getattr(W, "map_x", None), getattr(W, "map_y", None), out, raw, meta, W.mask)
        ix, iy, iv = invert_map(mx, my, raw.shape[1], raw.shape[0])
        iv = iv & (remap((out > 0).astype(np.float32), ix, iy, cv2.INTER_LINEAR, borderValue=0) > 0.999)
        g = remap(np.ascontiguousarray(out, np.float32), ix, iy, cv2.INTER_LINEAR, borderValue=0)
        return np.where(iv, 1 + np.round(np.clip(g, 0, 1) * 65534), 0).astype(np.uint16)
