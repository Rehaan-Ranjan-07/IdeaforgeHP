"""cv2.remap with OpenCV 5 numerics on OpenCV 4.x (the Jetson has opencv-contrib-python-headless 4.10.0.84).

Why: code_v7_fast was developed and tuned on OpenCV 5.0. OpenCV 5 interpolates at the exact float map coordinates;
OpenCV 4.x rounds every map coordinate to 1/32 px (INTER_TAB_SIZE) for INTER_LINEAR and INTER_CUBIC. That is not
only a small pixel change: nadir_invert.invert_map accepts a pixel only when its Newton residual is < 0.01 px, which a
1/32 px grid cannot reach, so on OpenCV 4.10 only ~25 % of the frame stayed valid instead of ~98 %.

remap() below is a drop-in for cv2.remap on single-channel float32 / uint16 images with float32 maps. On OpenCV >= 5
it IS cv2.remap. On OpenCV 4.x it reproduces OpenCV 5.0's SIMD kernels in numpy (modules/imgproc/src/
warp_kernels.simd.hpp, warp_common.*.hpp), including their fused multiply-adds (emulated in float64, exact except for
a double-rounding case of probability ~2^-29 per operation):
  INTER_LINEAR  v0 = fma(a, p01 - p00, p00); v1 = fma(a, p11 - p10, p10); v = fma(b, v1 - v0, v0)
                (uint16: computed in float32, rounded half-to-even, saturated)
  INTER_CUBIC   Keys A = -0.75: w0 = A(a(1-a)^2), w3 = A(a^2(1-a)), w1 = fma(a^2, fma(A+2, a, -(A+3)), 1),
                w2 = ((1 - w0) - w1) - w3; per row s = fma(p3, wx3, fma(p2, wx2, fma(p1, wx1, p0 wx0))),
                acc = fma(s, wy, acc); coordinates clamped to [-max(W,16), 2 max(W,16)] first
  INTER_NEAREST passed to cv2.remap (round half to even in both 4.10 and 5.0: identical)
Checked bit-exact against opencv-python 5.0.0.93 (cv2.remap) on random images and maps, borders included.

Version 7.0.0 (2026-12-04), new in the Jetson port. Target: Python 3.10, numpy 1.26.4, OpenCV 4.10.0.84.
"""
from __future__ import annotations

import cv2
import numpy as np

CV_MAJOR = int(cv2.__version__.split(".")[0])
NATIVE = CV_MAJOR >= 5                    # OpenCV 5 already has these numerics


def _fma(p, q, r):
    """float32 fused multiply-add round32(p * q + r), emulated in float64 (p * q is exact there)."""
    t = np.multiply(p, q, dtype=np.float64)
    t += r
    return t.astype(np.float32)


def _border_index(i, n, border):
    """Index of tap i (int array) in a row / column of n pixels for BORDER_REPLICATE / BORDER_REFLECT_101."""
    if border == cv2.BORDER_REFLECT_101 and n > 1:
        p = 2 * n - 2
        j = np.abs(i) % p
        return np.where(j >= n, p - j, j)
    return np.clip(i, 0, n - 1)


def _floor_split(m, lo=None, hi=None):
    """cvFloor of the float32 coordinates (int32) and the float32 fraction (OpenCV: v_floor, v_sub)."""
    m = np.asarray(m, np.float32)
    if lo is not None:
        m = np.minimum(np.maximum(m, np.float32(lo)), np.float32(hi))
    f = np.floor(m)
    frac = m - f
    with np.errstate(invalid="ignore"):         # NaN -> INT_MIN, as cvFloor
        fi = np.clip(f, -2.0 ** 30, 2.0 ** 30).astype(np.int32)
    return fi, frac


class _Taps:
    """Flat source offsets of the n x n interpolation taps, shared by every image remapped with the same maps
    (nadir_invert remaps six images per Newton step at the same points). BORDER_CONSTANT reads from the source padded
    by one pixel of the border value (any tap outside the image lands on that frame)."""

    def __init__(self, shape, mx, my, n, border, clamp=False):
        H, W = shape
        lo = {}
        if clamp:                               # bicubic: OpenCV clamps the coordinates first
            bw, bh = max(W, 16), max(H, 16)
            lo = dict(x=(-bw, 2 * bw), y=(-bh, 2 * bh))
        ix, self.a = _floor_split(mx, *lo.get("x", (None, None)))
        iy, self.b = _floor_split(my, *lo.get("y", (None, None)))
        s = (n - 1) // 2                         # linear: taps 0, 1; cubic: -1 .. 2
        self.pad = 1 if border == cv2.BORDER_CONSTANT else 0
        if self.pad:
            ci = [np.clip(ix - s + k, -1, W) + 1 for k in range(n)]
            ri = [(np.clip(iy - s + k, -1, H) + 1) * np.int32(W + 2) for k in range(n)]
            self.all_out = ((ix - s + 4) < 0) | ((ix - s + 4) >= W + 4) | ((iy - s + 4) < 0) | ((iy - s + 4) >= H + 4)
        else:
            ci = [_border_index(ix - s + k, W, border) for k in range(n)]
            ri = [_border_index(iy - s + k, H, border) * np.int32(W) for k in range(n)]
        self.ofs = [[r + c for c in ci] for r in ri]

    def source(self, src, bval):
        """The float32 source (padded with bval for BORDER_CONSTANT), flattened."""
        f = np.asarray(src, np.float32)
        if self.pad:
            f = np.pad(f, 1, mode="constant", constant_values=bval)
        return np.ascontiguousarray(f).ravel()

    def tap(self, flat, r, c):
        return np.take(flat, self.ofs[r][c])


def _linear(flat, t, bval):
    a, b = t.a, t.b
    p00, p01, p10, p11 = t.tap(flat, 0, 0), t.tap(flat, 0, 1), t.tap(flat, 1, 0), t.tap(flat, 1, 1)
    v0 = _fma(a, p01 - p00, p00)
    v1 = _fma(a, p11 - p10, p10)
    return _fma(b, v1 - v0, v0)


def _cubic_weights(t):
    A = np.float32(-0.75)
    one = np.float32(1.0)
    a2 = t * t
    bb = one - t
    b2 = bb * bb
    w0 = A * (t * b2)
    w3 = A * (a2 * bb)
    w1 = _fma(a2, _fma(np.float32(A + 2), t, np.float32(-(A + 3))), one)
    w2 = ((one - w0) - w1) - w3
    return w0, w1, w2, w3


def _cubic(flat, t, bval):
    wx, wy = _cubic_weights(t.a), _cubic_weights(t.b)
    acc = None
    for r in range(4):
        s = t.tap(flat, r, 0) * wx[0]
        for c in (1, 2, 3):
            s = _fma(t.tap(flat, r, c), wx[c], s)
        acc = s * wy[0] if acc is None else _fma(s, wy[r], acc)
    if t.pad:                              # every tap outside: the border value (OpenCV 5 may differ by 1 ulp here)
        acc = np.where(t.all_out, bval, acc)
    return acc


def supported(src, interpolation, borderMode) -> bool:
    """True when remap() reproduces OpenCV 5 for this input (always true on OpenCV 5)."""
    if NATIVE or interpolation == cv2.INTER_NEAREST:
        return True
    src = np.asarray(src)
    return (src.ndim == 2 and borderMode in (cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE, cv2.BORDER_REFLECT_101)
            and (interpolation == cv2.INTER_LINEAR and src.dtype in (np.float32, np.uint16)
                 or interpolation == cv2.INTER_CUBIC and src.dtype == np.float32))


def _check(src, interpolation, borderMode):
    src = np.asarray(src)
    if src.ndim != 2 or src.dtype not in (np.float32, np.uint16):
        raise NotImplementedError(f"cv_compat.remap: single-channel float32 / uint16 only, got {src.dtype} {src.shape}")
    if borderMode not in (cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE, cv2.BORDER_REFLECT_101):
        raise NotImplementedError(f"cv_compat.remap: border mode {borderMode} not supported")
    if interpolation not in (cv2.INTER_LINEAR, cv2.INTER_CUBIC) or (interpolation == cv2.INTER_CUBIC and src.dtype != np.float32):
        raise NotImplementedError(f"cv_compat.remap: interpolation {interpolation} on {src.dtype} not supported")
    return src


def _apply(src, t, interpolation, borderValue):
    bv = float(borderValue[0] if isinstance(borderValue, (tuple, list)) else borderValue)
    if src.dtype == np.uint16:
        bval = np.float32(min(max(round(bv), 0), 65535))      # saturate_cast<ushort>
    else:
        bval = np.float32(bv)
    flat = t.source(src, bval)
    out = (_linear if interpolation == cv2.INTER_LINEAR else _cubic)(flat, t, bval)
    if src.dtype == np.uint16:
        return np.clip(np.rint(out), 0, 65535).astype(np.uint16)
    return out


def remap(src, map_x, map_y, interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=0):
    """cv2.remap(src, map_x, map_y, interpolation, borderMode=, borderValue=) with OpenCV 5 numerics (see module doc).
    Supported on OpenCV 4.x: one channel, float32 or uint16 (cubic: float32), float32 maps, BORDER_CONSTANT /
    BORDER_REPLICATE / BORDER_REFLECT_101; INTER_NEAREST goes straight to cv2.remap."""
    if NATIVE or interpolation == cv2.INTER_NEAREST:
        return cv2.remap(src, map_x, map_y, interpolation, borderMode=borderMode, borderValue=borderValue)
    src = _check(src, interpolation, borderMode)
    t = _Taps(src.shape, map_x, map_y, 2 if interpolation == cv2.INTER_LINEAR else 4, borderMode,
              clamp=interpolation == cv2.INTER_CUBIC)
    return _apply(src, t, interpolation, borderValue)


def remap_multi(srcs, map_x, map_y, interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=0):
    """[remap(s, map_x, map_y, ...) for s in srcs] (same-shape sources), computing the tap positions once."""
    if NATIVE or interpolation == cv2.INTER_NEAREST:
        return [cv2.remap(s, map_x, map_y, interpolation, borderMode=borderMode, borderValue=borderValue) for s in srcs]
    srcs = [_check(s, interpolation, borderMode) for s in srcs]
    if len({s.shape for s in srcs}) > 1:
        raise ValueError("cv_compat.remap_multi: sources must have one shape")
    t = _Taps(srcs[0].shape, map_x, map_y, 2 if interpolation == cv2.INTER_LINEAR else 4, borderMode,
              clamp=interpolation == cv2.INTER_CUBIC)
    return [_apply(s, t, interpolation, borderValue) for s in srcs]
