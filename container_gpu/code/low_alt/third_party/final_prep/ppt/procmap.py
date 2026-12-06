"""Processed-frame support: lets the DEM block take a frame that was already warped (e.g. MaDCoW) on the raw grid.

A warped frame has no camera model of its own. The warp step must save, per frame, the map
    M: processed pixel -> raw-sensor pixel   (map_x, map_y in cv2.remap convention:
                                              processed(y, x) = raw(map_y[y, x], map_x[y, x]))
The DEM block computes ground cell -> raw-sensor pixel from the calibration as usual, then sends that sensor
position through M^-1 (raw pixel -> processed pixel) and samples the processed frame there: ONE resampling of the
processed image, exact geometry. This is the same method as nadir.py's processed mode (invert_map is taken from it).
"""
from __future__ import annotations

import cv2
import numpy as np


def _remap(src, mx, my, border=-1e6):
    return cv2.remap(np.ascontiguousarray(src, np.float32), np.ascontiguousarray(mx, np.float32),
                     np.ascontiguousarray(my, np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=float(border))


def invert_map(mx, my, sw, sh, iters=30, tol=0.01):
    """processed -> sensor map  ->  sensor -> processed map on the sw x sh sensor grid (Newton, from nadir.py).
    Returns ix, iy (float32, sensor-sized) and a validity mask (converged and inside the processed frame)."""
    Hp, Wp = mx.shape
    mx, my = mx.astype(np.float32), my.astype(np.float32)
    good = (mx >= 0) & (my >= 0)                                    # MaDCoW marks unmapped canvas with -1
    jxx, jxy = np.gradient(mx, axis=1), np.gradient(mx, axis=0)
    jyx, jyy = np.gradient(my, axis=1), np.gradient(my, axis=0)
    sy, sx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    yy, xx = np.mgrid[0:Hp:4, 0:Wp:4]
    fin = good[::4, ::4] & np.isfinite(mx[::4, ::4]) & np.isfinite(my[::4, ::4])
    S = np.stack([mx[::4, ::4][fin], my[::4, ::4][fin], np.ones(fin.sum())], 1)
    coef, *_ = np.linalg.lstsq(S, np.stack([xx[fin], yy[fin]], 1).astype(np.float64), rcond=None)
    x = (coef[0, 0] * sx + coef[1, 0] * sy + coef[2, 0]).astype(np.float32)
    y = (coef[0, 1] * sx + coef[1, 1] * sy + coef[2, 1]).astype(np.float32)
    for _ in range(iters):
        x, y = np.clip(x, 0, Wp - 1), np.clip(y, 0, Hp - 1)
        rx = sx - cv2.remap(mx, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ry = sy - cv2.remap(my, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a = cv2.remap(jxx, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b = cv2.remap(jxy, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        c = cv2.remap(jyx, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        d = cv2.remap(jyy, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        det = a * d - b * c
        det = np.where(np.abs(det) < 1e-6, 1e-6, det)
        dx, dy = (d * rx - b * ry) / det, (-c * rx + a * ry) / det
        n = np.maximum(np.hypot(dx, dy) / 5.0, 1.0)                  # cap the step at 5 px
        x, y = x + dx / n, y + dy / n
    rx = sx - _remap(mx, x, y)
    ry = sy - _remap(my, x, y)
    ok = (np.hypot(rx, ry) < tol) & (x >= 0) & (x <= Wp - 1) & (y >= 0) & (y <= Hp - 1)
    return x.astype(np.float32), y.astype(np.float32), ok


def compose(mu, mv, valid, src_inv, proc_shape):
    """Ground -> sensor tables (mu, mv) + sensor -> processed inverse (ix, iy, iv)  ->  ground -> processed tables."""
    ix, iy, iv = src_inv
    px, py = _remap(ix, mu, mv), _remap(iy, mu, mv)
    inside = _remap(iv.astype(np.float32), mu, mv, 0) > 0.999
    Hs, Ws = proc_shape[:2]
    ok = valid & inside & (px >= 0) & (px <= Ws - 1) & (py >= 0) & (py <= Hs - 1)
    return np.where(ok, px, -10).astype(np.float32), np.where(ok, py, -10).astype(np.float32), ok
