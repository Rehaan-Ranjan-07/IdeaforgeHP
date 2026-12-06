"""Normalise intensities and enhance contrast (float32 [0, 1] in and out).

robust_normalize: percentile stretch on valid pixels. adaptive_wallis: content-adaptive Wallis filter plus a final
gamma; its parameters follow scene contrast and gradient, so flat or hazy frames get a stronger correction. clahe:
mask-aware CLAHE on 16 bits (pixels outside the mask are filled with the nearest valid value). CLAHE runs last, after
the Restormer denoising, because it amplifies residual noise; image_proc.Preprocessor runs Wallis as part of the MaDCoW
step.
"""
from __future__ import annotations

import cv2
import numpy as np


def robust_normalize(x: np.ndarray, valid: np.ndarray | None = None, low: float = 1.0, high: float = 99.0):
    """Stretch the low..high percentiles of the valid pixels to [0, 1]; return (image, lo, hi)."""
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
    """Apply the content-adaptive, mask-aware Wallis filter and gamma; return (image, parameter dict)."""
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
    # Mask-normalised local statistics keep the black canvas borders out of the window.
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
    """Apply mask-aware CLAHE on 16 bits, blended with the input; return (image, parameter dict)."""
    v = np.ones(x.shape, bool) if valid is None else valid
    u = np.round(np.clip(x, 0, 1) * 65535).astype(np.uint16)
    if valid is not None:   # Nearest-valid fill keeps the canvas from darkening the tiles (as final_prep's clahe)
        from scipy.ndimage import distance_transform_edt
        idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        u = np.round(np.clip(x[tuple(idx)], 0, 1) * 65535).astype(np.uint16)
    y = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(u).astype(np.float32) / 65535
    out = (1 - blend) * x + blend * y
    out[~v] = 0
    return out.astype(np.float32), {"clip": clip, "tiles": tiles, "blend": blend}
