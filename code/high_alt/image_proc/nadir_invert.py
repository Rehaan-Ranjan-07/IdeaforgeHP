"""invert_map (+ _remap) copied verbatim from nadir.py of madcow_saved_maps.zip: MaDCoW map (processed -> sensor) inverted onto the
sensor grid by Newton iterations.

Version 7.0.0 (2026-12-04), ported from code_v7_fast ppt/preprocess/nadir_invert.py. Target: Python 3.10, numpy 1.26.4,
OpenCV 4.10.0.84. Only change: cv2.remap -> cv_compat.remap / remap_multi (OpenCV 5 numerics on OpenCV 4.x; with 4.10's
1/32 px map rounding the 0.01 px convergence test failed on ~75 % of the frame). The six remaps of one Newton step share
their sample points (remap_multi): same numbers, computed once.
"""
import cv2
import numpy as np

from high_alt.image_proc.cv_compat import remap, remap_multi


def _remap(src, mx, my, border=-1e6):
    return remap(np.ascontiguousarray(src, np.float32), np.ascontiguousarray(mx, np.float32),
                 np.ascontiguousarray(my, np.float32), cv2.INTER_LINEAR,
                 borderMode=cv2.BORDER_CONSTANT, borderValue=float(border))


def invert_map(mx, my, sw, sh, iters=30, tol=0.01):
    """Step C: processed -> sensor map  ->  sensor -> processed map on the sw x sh sensor grid.
    Newton iterations with the map's own Jacobian, started from a least-squares affine fit.
    Returns ix, iy (float32, sensor-sized) and a validity mask (converged and inside the processed frame)."""
    Hp, Wp = mx.shape
    mx, my = mx.astype(np.float32), my.astype(np.float32)
    jxx, jxy = np.gradient(mx, axis=1), np.gradient(mx, axis=0)      # d mx / dx, d mx / dy
    jyx, jyy = np.gradient(my, axis=1), np.gradient(my, axis=0)
    sy, sx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    yy, xx = np.mgrid[0:Hp:4, 0:Wp:4]
    fin = np.isfinite(mx[::4, ::4]) & np.isfinite(my[::4, ::4])
    S = np.stack([mx[::4, ::4][fin], my[::4, ::4][fin], np.ones(fin.sum())], 1)
    coef, *_ = np.linalg.lstsq(S, np.stack([xx[fin], yy[fin]], 1).astype(np.float64), rcond=None)
    x = (coef[0, 0] * sx + coef[1, 0] * sy + coef[2, 0]).astype(np.float32)
    y = (coef[0, 1] * sx + coef[1, 1] * sy + coef[2, 1]).astype(np.float32)
    for _ in range(iters):
        x, y = np.clip(x, 0, Wp - 1), np.clip(y, 0, Hp - 1)
        qx, qy, a, b, c, d = remap_multi((mx, my, jxx, jxy, jyx, jyy), x, y, cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)
        rx = sx - qx
        ry = sy - qy
        det = a * d - b * c
        det = np.where(np.abs(det) < 1e-6, 1e-6, det)
        dx, dy = (d * rx - b * ry) / det, (-c * rx + a * ry) / det
        n = np.maximum(np.hypot(dx, dy) / 5.0, 1.0)                  # cap the step at 5 px
        x, y = x + dx / n, y + dy / n
    rx = sx - _remap(mx, x, y)
    ry = sy - _remap(my, x, y)
    ok = (np.hypot(rx, ry) < tol) & (x >= 0) & (x <= Wp - 1) & (y >= 0) & (y <= Hp - 1)
    return x.astype(np.float32), y.astype(np.float32), ok
