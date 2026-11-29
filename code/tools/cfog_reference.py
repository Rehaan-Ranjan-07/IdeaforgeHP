"""Standalone CFOG (numpy + OpenCV only): the base descriptor and the two stage-3 edge variants.

    from cfog_reference import cfog
    F_base   = cfog(img, mask)                       # original CFOG
    F_sobel5 = cfog(img, mask, variant="sobel5")      # 5x5 Sobel derivative
    F_grad15 = cfog(img, mask, variant="grad1.5")     # 1.5 px Gaussian pre-blur

    python cfog_reference.py          # self-check: prints checksums to compare with the ones in the report

The output is identical (to float32 rounding) to ppt.matching.dense.cfog of the tested pipeline with the same
setting (base: no flag; sobel5: --edge-ksize 5; grad1.5: --edge-grad 1.5). Use it to check your own implementation,
or copy the few lines that differ (marked VARIANT below) into your CFOG.

Steps (all variants):
 1. brightness stretch: 1st..99th percentile of the valid pixels -> 0..1, clipped; invalid pixels = median
 2. Gaussian pre-blur, sigma_grad = 1 px                       <- VARIANT grad1.5: 1.5 px
 3. gradient gx, gy: Sobel 3x3 (cv2.Sobel, ksize=3)             <- VARIANT sobel5: separable 5x5 derivative
 4. 9 unsigned orientation channels |gx cos t + gy sin t|, t = k * 180/9 deg
 5. spatial pooling: Gaussian blur of each channel, sigma_space = 2.5 px
 6. smoothing across neighbouring orientations: 0.25 / 0.5 / 0.25 (wrapping)
 7. per-pixel L2 normalisation (only the edge DIRECTION counts, not contrast)
 8. invalid pixels set to 0
"""
from __future__ import annotations

import cv2
import numpy as np

VARIANTS = ("base", "sobel5", "grad1.5")


def _sobel5_kernels():
    """Separable 5x5 Sobel derivative kernels, normalised (scale does not matter after step 7):
    derivative [-1, -2, 0, 2, 1] / 8 along the axis, smoothing [1, 4, 6, 4, 1] / 16 across it."""
    dx = cv2.getDerivKernels(1, 0, 5, normalize=True)
    dy = cv2.getDerivKernels(0, 1, 5, normalize=True)
    f = lambda k: k.ravel().astype(np.float32)  # noqa: E731
    return (f(dx[0]), f(dx[1])), (f(dy[0]), f(dy[1]))


def cfog(img, mask=None, variant: str = "base", n_orient: int = 9, sigma_grad: float = 1.0,
         sigma_space: float = 2.5) -> np.ndarray:
    """Per-pixel oriented-gradient descriptor, shape (H, W, n_orient), float32, L2-normalised per pixel."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    a = img.astype(np.float32)
    if a.ndim == 3:
        a = a.mean(-1)
    v = a[mask] if mask is not None and mask.any() else a.ravel()
    lo, hi = np.percentile(v, [1, 99]) if v.size else (0.0, 1.0)
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    if mask is not None:
        a = np.where(mask, a, float(np.median(a[mask])) if mask.any() else 0.0).astype(np.float32)

    # VARIANT grad1.5: pre-blur 1.5x wider
    sg = sigma_grad * (1.5 if variant == "grad1.5" else 1.0)
    a = cv2.GaussianBlur(a, (0, 0), sg)

    # VARIANT sobel5: 5x5 separable derivative instead of the 3x3 Sobel (border reflect-101 in both)
    if variant == "sobel5":
        (xk, yk), (xk2, yk2) = _sobel5_kernels()
        gx = cv2.sepFilter2D(a, cv2.CV_32F, xk, yk)
        gy = cv2.sepFilter2D(a, cv2.CV_32F, xk2, yk2)
    else:
        gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)

    th = np.arange(n_orient) * np.pi / n_orient
    ch = np.stack([np.abs(gx * np.cos(t) + gy * np.sin(t)) for t in th], -1)
    for k in range(n_orient):
        ch[..., k] = cv2.GaussianBlur(ch[..., k], (0, 0), sigma_space)
    ch = 0.25 * np.roll(ch, 1, -1) + 0.5 * ch + 0.25 * np.roll(ch, -1, -1)
    ch /= np.linalg.norm(ch, axis=-1, keepdims=True) + 1e-6
    if mask is not None:
        ch[~mask] = 0
    return ch


def test_image():
    """Deterministic 16-bit test image (texture + edges + noise) with an invalid corner."""
    rng = np.random.default_rng(12345)
    y, x = np.mgrid[0:256, 0:320].astype(np.float32)
    img = 20000 + 3000 * np.sin(x / 9.0) * np.cos(y / 13.0) + 2500 * ((x - 160) ** 2 + (y - 128) ** 2 < 60 ** 2)
    img += 4000 * (x > 0.7 * y + 120) + rng.normal(0, 400, img.shape)
    img = np.clip(img, 0, 65535).astype(np.uint16)
    mask = np.ones(img.shape, bool)
    mask[:40, :60] = False
    return img, mask


if __name__ == "__main__":
    img, mask = test_image()
    for v in VARIANTS:
        F = cfog(img, mask, variant=v)
        print(f"{v:8s} shape {F.shape}  sum {F.sum(dtype=np.float64):.4f}  "
              f"F[100, 150] = {np.array2string(F[100, 150], precision=5, separator=', ')}")
