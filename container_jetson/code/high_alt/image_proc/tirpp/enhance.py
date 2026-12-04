"""Intensity normalisation and contrast enhancement (float32 [0,1] in and out).

* ``robust_normalize``: the notebook's percentile stretch, computed on valid pixels only.
* ``adaptive_wallis``: the notebook's content-adaptive Wallis filter (unchanged
  maths) plus its final gamma. The parameters respond to scene contrast and
  gradient, so flat or hazy frames (the 120-175 m band on d1) get more help
  and textured frames get less.
* ``clahe``: mask-aware CLAHE on a 16-bit internal representation, so no 8-bit banding.

Enhancement is the LAST stage. It amplifies whatever noise is still present,
so it must come after denoising. The order benchmark confirms this.

Version 7.0.0 (2026-12-04), ported from code_v7_fast ppt/preprocess/tirpp/enhance.py. Target: Python 3.10, numpy 1.26.4,
OpenCV 4.10.0.84. Only change: clahe(valid=...) raises NotImplementedError (tirpp/denoise.py was never shipped).
"""
from __future__ import annotations

import cv2
import numpy as np


def robust_normalize(x: np.ndarray, valid: np.ndarray | None = None, low: float = 1.0, high: float = 99.0):
    v = np.ones(x.shape, bool) if valid is None else valid
    lo, hi = np.percentile(x[v], [low, high])
    if hi <= lo:
        hi = lo + 1.0
    y = np.clip((x.astype(np.float32) - lo) / (hi - lo), 0, 1)
    if valid is not None:
        y[~valid] = 0
    return y.astype(np.float32), float(lo), float(hi)


def adaptive_wallis(x: np.ndarray, valid: np.ndarray | None = None, radius: int = 15, blend: float = 0.30,
                    c_min=0.08, c_max=0.24, std_min=0.075, std_max=0.12, detail_min=0.0, detail_max=0.02,
                    gamma: float = 0.95):
    v = np.ones(x.shape, bool) if valid is None else valid
    x = x.astype(np.float32)
    vals = x[v]
    scene_std = float(vals.std())
    gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
    grad_mean = float(np.sqrt(gx ** 2 + gy ** 2)[v].mean())
    cf = np.clip((0.13 - scene_std) / 0.13, 0, 1)
    wc = c_min + cf * (c_max - c_min)
    tstd = std_min + cf * (std_max - std_min)
    gf = np.clip((0.10 - grad_mean) / 0.10, 0, 1)
    dg = detail_min + gf * (detail_max - detail_min)
    k = 2 * radius + 1
    # mask-normalised local statistics (black canvas borders must not enter the window)
    w = v.astype(np.float32)
    sw = cv2.boxFilter(w, cv2.CV_32F, (k, k), normalize=False, borderType=cv2.BORDER_REFLECT_101) + 1e-6
    lm = cv2.boxFilter(x * w, cv2.CV_32F, (k, k), normalize=False, borderType=cv2.BORDER_REFLECT_101) / sw
    lm2 = cv2.boxFilter(x * x * w, cv2.CV_32F, (k, k), normalize=False, borderType=cv2.BORDER_REFLECT_101) / sw
    ls = np.sqrt(np.maximum(lm2 - lm * lm, 1e-6))
    gain = tstd / (wc * ls + (1 - wc) * tstd)
    wal = np.clip((x - lm) * gain + 0.5, 0, 1)
    out = (1 - blend) * x + blend * wal
    if dg > 0:
        out = out + dg * (out - cv2.GaussianBlur(out, (0, 0), 1.0))
    out = np.power(np.clip(out, 0, 1), gamma)
    out[~v] = 0
    return out.astype(np.float32), {"scene_std": scene_std, "mean_gradient": grad_mean, "wallis_c": float(wc),
                                    "target_std": float(tstd), "detail_gain": float(dg)}


def clahe(x: np.ndarray, valid: np.ndarray | None = None, clip: float = 2.0, tiles: int = 8, blend: float = 1.0):
    v = np.ones(x.shape, bool) if valid is None else valid
    u = np.round(np.clip(x, 0, 1) * 65535).astype(np.uint16)
    if valid is not None:   # fill outside with reflection-like nearest values so tiles are not dragged down
        # v7 imported fill_invalid from tirpp/denoise.py here, a module code_v7_fast never shipped (unreachable from
        # Preprocessor: clahe() is not called by the pipeline). Fail clearly instead of with an ImportError.
        raise NotImplementedError("enhance.clahe(valid=...) needs tirpp/denoise.py (fill_invalid), "
                                  "which is not shipped in code_v7_fast; call clahe() without valid")
    y = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(u).astype(np.float32) / 65535
    out = (1 - blend) * x + blend * y
    out[~v] = 0
    return out.astype(np.float32), {"clip": clip, "tiles": tiles, "blend": blend}
