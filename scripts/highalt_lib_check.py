#!/usr/bin/env python3
"""Compare the library calls the high-altitude code relies on between two Python environments.

    python scripts/highalt_lib_check.py save OUT.npz      # in each environment (needs numpy, OpenCV, scipy)
    python scripts/highalt_lib_check.py diff A.npz B.npz  # anywhere (needs numpy)

`save` runs one fixed, seeded input through every OpenCV / numpy / scipy function that code/pipelines/high_alt/ppt calls on image data (the list in
docs/high_alt/LIBRARY_VERSIONS.md) and stores the results; `diff` prints the largest and the mean absolute difference per call and the value range
of the result. It does not need torch, weights, a GPU or a map. The CUDA kernels of torch (rfft2, conv2d, avg_pool2d, nanquantile) are not covered.
"""
import sys

import numpy as np


def calls():
    import cv2
    from scipy import fft as sfft
    from scipy import optimize
    rng = np.random.default_rng(5)
    f32 = cv2.GaussianBlur(rng.random((256, 320)).astype(np.float32), (0, 0), 3)
    u16, u8 = (f32 * 60000).astype(np.uint16), (f32 * 250).astype(np.uint8)
    h, w = f32.shape
    yy, xx = np.mgrid[0:300, 0:340].astype(np.float32)
    mx = (xx * 0.93 + 3.3 + 8 * np.sin(yy / 17)).astype(np.float32)
    my = (yy * 1.07 - 2.1 + 6 * np.cos(xx / 23)).astype(np.float32)
    rot = cv2.getRotationMatrix2D((160, 128), 3.7, 1.03)
    kx, ky = cv2.getDerivKernels(1, 0, 3)
    x = np.linspace(0, 3, 50)
    y = np.cos(x) * 2
    out = {
        "remap_u16_linear": cv2.remap(u16, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
        "remap_u8_linear": cv2.remap(u8, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
        "remap_f32_linear": cv2.remap(f32, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
        "remap_f32_nearest": cv2.remap(f32, mx, my, cv2.INTER_NEAREST),
        "resize_area_u8_x0.37": cv2.resize(u8, None, fx=0.37, fy=0.37, interpolation=cv2.INTER_AREA),
        "resize_area_u16_x0.37": cv2.resize(u16, None, fx=0.37, fy=0.37, interpolation=cv2.INTER_AREA),
        "resize_area_f32_x0.37": cv2.resize(f32, None, fx=0.37, fy=0.37, interpolation=cv2.INTER_AREA),
        "resize_linear_f32_x1.7": cv2.resize(f32, None, fx=1.7, fy=1.7, interpolation=cv2.INTER_LINEAR),
        "warpAffine_f32": cv2.warpAffine(f32, rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
        "warpAffine_u16": cv2.warpAffine(u16, rot, (w, h), flags=cv2.INTER_LINEAR),
        "GaussianBlur_f32": cv2.GaussianBlur(f32, (0, 0), 2.5),
        "Sobel_f32": cv2.Sobel(f32, cv2.CV_32F, 1, 0, ksize=3),
        "sepFilter2D_f32": cv2.sepFilter2D(f32, cv2.CV_32F, kx, ky, borderType=cv2.BORDER_REPLICATE),
        "blur_f32": cv2.blur(f32, (5, 5)),
        "boxFilter_f32": cv2.boxFilter(f32, -1, (7, 7)),
        "erode_u8": cv2.erode((f32 > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8)),
        "copyMakeBorder": cv2.copyMakeBorder(f32, 4, 4, 4, 4, cv2.BORDER_REFLECT),
        "getRotationMatrix2D": rot,
        "np_percentile": np.percentile(f32, [0.1, 2, 50, 98, 99.9]),
        "np_fftfreq": np.fft.fftfreq(320, 0.7),
        "scipy_rfft2": np.abs(sfft.rfft2(f32)),
        "scipy_irfft2_roundtrip": sfft.irfft2(sfft.rfft2(f32), s=f32.shape),
        "least_squares": optimize.least_squares(lambda p: p[0] * x + p[1] * np.sin(y) - p[2], [1, 1, 0.1]).x,
    }
    return {k: np.asarray(v, np.float64).ravel() for k, v in out.items()}


def main(argv):
    if len(argv) == 3 and argv[1] == "save":
        import cv2
        import scipy
        np.savez(argv[2], **calls())
        print(f"saved {argv[2]}: OpenCV {cv2.__version__}, numpy {np.__version__}, scipy {scipy.__version__}")
        return 0
    if len(argv) == 4 and argv[1] == "diff":
        a, b = np.load(argv[2]), np.load(argv[3])
        print(f"{'call':26s} {'max|d|':>10s} {'mean|d|':>10s} {'range':>10s}")
        for k in a.files:
            d = np.abs(a[k] - b[k])
            print(f"{k:26s} {d.max():10.3g} {d.mean():10.3g} {np.ptp(a[k]):10.3g}")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
