#!/usr/bin/env python3
"""M1 fallback: build a nadir.py calibration JSON from the metadata CSV's OpenCV lens.

The default calibration is calib_fit_transform.json, made by the team's fit_transform.py:

    python -I fit_transform.py qc_sheet.png calib_fit_transform.json

This file is the alternative (`run_pipeline.py --calib csv`). It fits nadir.py's lens
model (two radial terms k1, k2 relative to R, one centre, one focal length) to the
CSV's OpenCV model (k1, k2, k3, p1, p2, fx, fy, cx, cy) by least squares over every
pixel. nadir.py's model cannot copy the tangential terms or fx != fy, so the fit lands
within 2 px of OpenCV on 94% of pixels (mean 0.7 px); the extreme corners differ by
up to ~20 px.

  python calib_from_csv.py <metadata.csv> <out.json>
"""
import csv
import json
import sys

import cv2
import numpy as np


def calib_from_row(row, W=320, H=256):
    """Returns (calib dict in nadir.py's format, fit report)."""
    fx, fy, cx, cy = (float(row[k]) for k in ("cam_fx", "cam_fy", "cam_cx", "cam_cy"))
    dist = np.array([float(row[k]) for k in ("cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3")])
    f = 0.5 * (fx + fy)
    c = np.array([cx, cy])
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    P = np.stack([u.ravel(), v.ravel()], 1).astype(np.float64)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    target = cv2.undistortPoints(P.reshape(-1, 1, 2), K, dist).reshape(-1, 2) * f + c
    d = (P - c) / f
    r2 = (d * d).sum(1)
    A = np.stack([np.r_[(P - c)[:, 0] * r2, (P - c)[:, 1] * r2],
                  np.r_[(P - c)[:, 0] * r2 ** 2, (P - c)[:, 1] * r2 ** 2]], 1)
    b = np.r_[(target - P)[:, 0], (target - P)[:, 1]]
    k1, k2 = np.linalg.lstsq(A, b, rcond=None)[0]
    fit = c + (P - c) * (1 + k1 * r2[:, None] + k2 * r2[:, None] ** 2)
    err = np.hypot(*(fit - target).T)
    calib = dict(k1=float(k1), k2=float(k2), center=[cx, cy], R=f, f=f, panels=[],
                 source="fitted from metadata.csv OpenCV lens (calib_from_csv.py)")
    report = dict(mean_px=float(err.mean()), p99_px=float(np.percentile(err, 99)),
                  max_px=float(err.max()), within_2px=float((err <= 2).mean()))
    return calib, report


INTRINSIC_COLUMNS = ("cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2")


def calib_from_rows(rows):
    """One calibration for a set of rows; refuses if their intrinsics differ."""
    if len({tuple(r[k] for k in INTRINSIC_COLUMNS) for r in rows}) > 1:
        raise ValueError("intrinsics differ between rows; per-row calibration is not implemented")
    return calib_from_row(rows[0])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], newline="") as fh:
        calib, rep = calib_from_rows(list(csv.DictReader(fh)))
    with open(sys.argv[2], "w") as fh:
        json.dump(dict(calib, fit_report=rep), fh, indent=1)
    print(f"k1={calib['k1']:.4f} k2={calib['k2']:.4f} f={calib['f']:.2f} | vs OpenCV: mean {rep['mean_px']:.2f} px, "
          f"{rep['within_2px']:.1%} within 2 px, max {rep['max_px']:.1f} px -> {sys.argv[2]}")
