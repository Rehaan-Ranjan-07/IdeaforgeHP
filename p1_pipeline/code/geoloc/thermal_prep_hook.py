"""TP1 (P1_ACCURACY_EXPERIMENTS.md, pre-registered 25 Nov 2026): a thin, env-var-gated bridge to the
teammate's `ThermalPrep` (preprocessing/deploy/thermal_prep.py) -- devignette + destripe + Restormer
denoise on the raw 16-bit sensor frame, BEFORE nadir rectification. Default OFF: `maybe_preprocess()`
then returns the input path unchanged, a true no-op, so nothing in the existing pipeline is affected
unless GEOLOC_THERMAL_PREP=1 is set. Runs once per frame (cached to disk), shared by both retrieval
models, since this only changes the UAV frame, never the satellite map.

    GEOLOC_THERMAL_PREP=1                          turn TP1 on (default off)
    GEOLOC_THERMAL_PREP_DIR=path/to/preprocessing/deploy   where thermal_prep.py / weights / maps live
    GEOLOC_THERMAL_PREP_CACHE=path/to/cache/dir     where denoised frames are cached (made if missing)
"""
import os

import cv2
import numpy as np

ON = os.environ.get("GEOLOC_THERMAL_PREP") == "1"
PREP_DIR = os.environ.get("GEOLOC_THERMAL_PREP_DIR", "<set GEOLOC_THERMAL_PREP_DIR>")
CACHE_DIR = os.environ.get("GEOLOC_THERMAL_PREP_CACHE", "")

_prep = None  # lazy singleton: only constructed (and only then does torch/the checkpoint load) if ON


def _get_prep():
    global _prep
    if _prep is None:
        if not os.path.isdir(PREP_DIR):
            raise RuntimeError(f"GEOLOC_THERMAL_PREP_DIR is not a folder: {PREP_DIR}")
        import sys
        if PREP_DIR not in sys.path:
            sys.path.insert(0, PREP_DIR)
        from thermal_prep import ThermalPrep
        _prep = ThermalPrep(os.path.join(PREP_DIR, "camera_maps.npz"),
                            os.path.join(PREP_DIR, "restormer_thermal_merged.pth"))
    return _prep


def maybe_preprocess(path):
    """OFF (default): returns `path` unchanged -- byte-identical to the pipeline without TP1.
    ON: denoises the raw 16-bit frame at `path` (devignette -> destripe -> Restormer), caches the
    result as a 16-bit PNG next to CACHE_DIR (named by the source file's own name, so a frame is only
    ever processed once across every run/model that uses it), and returns the CACHED file's path for
    nadir_crop() to read instead of the original."""
    if not ON:
        return path
    os.makedirs(CACHE_DIR, exist_ok=True)
    cached = os.path.join(CACHE_DIR, os.path.basename(path))
    if os.path.exists(cached):
        return cached
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    out, info = _get_prep()(raw)
    out16 = np.clip(np.round(out), 1, 65535).astype(np.uint16)
    cv2.imwrite(cached, out16)
    return cached
