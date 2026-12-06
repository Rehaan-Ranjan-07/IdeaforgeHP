"""Score answers as the problem statement does: sigma = sqrt(8^2 + (3 GSD)^2), GSD = max(h, 100) / f.

Error <= 1/2/4/8 sigma -> +10/+6/+3/0, beyond 8 sigma -> -20, no answer -> 0; score = points / (10 x frames).
"""
from __future__ import annotations

import numpy as np

POINT_BANDS = [(1, 10), (2, 6), (4, 3), (8, 0)]  # (upper bound in sigma, points)
WRONG_POINTS = -20


def ps_sigma(h_takeoff, f_px):
    """Return the problem-statement tolerance sigma (metres) for height above take-off and focal length (px)."""
    gsd = np.maximum(np.asarray(h_takeoff, float), 100.0) / f_px
    return np.sqrt(8.0 ** 2 + (3.0 * gsd) ** 2)


def ps_points(err_m, sigma):
    """Return the points for each error; a NaN error means no match (0 points)."""
    err = np.asarray(err_m, float)
    s = np.broadcast_to(np.asarray(sigma, float), err.shape)
    pts = np.full(err.shape, WRONG_POINTS, float)
    for k, p in reversed(POINT_BANDS):
        pts = np.where(err <= k * s, p, pts)
    return np.where(np.isnan(err), 0.0, pts)


def accuracy_score(points) -> float:
    """Return points / (10 x frames), or NaN for an empty input."""
    points = np.asarray(points, float)
    return float(points.sum() / (10.0 * len(points))) if len(points) else float("nan")


def error_m(lat, lon, lat_true, lon_true):
    """Return the WGS84 ellipsoid distance (m) between answers and truth; NaN where there is no answer."""
    from pyproj import Geod
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    lat_t, lon_t = np.asarray(lat_true, float), np.asarray(lon_true, float)
    out = np.full(np.broadcast(lat, lon, lat_t, lon_t).shape, np.nan)
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(lat_t) & np.isfinite(lon_t)
    if ok.any():
        _, _, d = Geod(ellps="WGS84").inv(lon[ok], lat[ok], lon_t[ok], lat_t[ok])
        out[ok] = d
    return out
