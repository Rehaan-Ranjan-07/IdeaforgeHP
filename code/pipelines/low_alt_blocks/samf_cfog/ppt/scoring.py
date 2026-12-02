"""Problem-statement scoring: sigma = sqrt(8^2 + (3 * GSD)^2), GSD = max(h, 100) / f."""
from __future__ import annotations

import numpy as np

POINT_BANDS = [(1, 10), (2, 6), (4, 3), (8, 0)]  # (upper bound in sigma, points)
WRONG_POINTS = -20


def ps_sigma(h_takeoff, f_px):
    gsd = np.maximum(np.asarray(h_takeoff, float), 100.0) / f_px
    return np.sqrt(8.0 ** 2 + (3.0 * gsd) ** 2)


def ps_points(err_m, sigma):
    """Points for each error; NaN error means 'no match' (0 points)."""
    err = np.asarray(err_m, float)
    s = np.broadcast_to(np.asarray(sigma, float), err.shape)
    pts = np.full(err.shape, WRONG_POINTS, float)
    for k, p in reversed(POINT_BANDS):
        pts = np.where(err <= k * s, p, pts)
    return np.where(np.isnan(err), 0.0, pts)


def accuracy_score(points) -> float:
    points = np.asarray(points, float)
    return float(points.sum() / (10.0 * len(points))) if len(points) else float("nan")
