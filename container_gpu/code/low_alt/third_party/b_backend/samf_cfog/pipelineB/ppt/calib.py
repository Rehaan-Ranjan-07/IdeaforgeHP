"""Boresight calibration: fit the small fixed camera misalignment from matched frames.

Input per frame: matched points as (source pixel, ground N/E relative to the frame's logged
position), the observed attitude, altitude and camera. We find 3 boresight angles (+ optionally
a constant N/E position bias, which separates a GPS offset from a tilt because a tilt's ground
shift rotates with heading while a GPS offset does not) that best re-project the ground points.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .geometry import boresight, ground_to_pixel


def _residuals(params, corrs, adapter, fit_bias, weighted=True):
    """Re-projection residuals in pixels. bias = true camera position - logged position (N, E)."""
    R_b = boresight(*params[:3])
    bias = params[3:5] if fit_bias else np.zeros(2)
    res = []
    for c in corrs:
        R = adapter.R_nc(*c["att"], R_b)
        uv, ok = ground_to_pixel(c["ground_ne"] - bias, c["cam"], R, c["h"])
        r = np.where(ok[:, None], uv - c["src_px"], 50.0)
        res.append((r / np.sqrt(len(r)) if weighted else r).ravel())  # each frame counts equally
    return np.concatenate(res)


def rms_px(corrs, adapter, rx=0.0, ry=0.0, rz=0.0, bias_n=0.0, bias_e=0.0) -> float:
    r = _residuals(np.array([rx, ry, rz, bias_n, bias_e]), corrs, adapter, True, weighted=False)
    return float(np.sqrt(np.mean(r ** 2)))


def fit_boresight(corrs, adapter, fit_bias: bool = True, f_scale_px: float = 2.0):
    """Returns dict(rx, ry, rz [deg], bias_n, bias_e [m], rms_before_px, rms_after_px, R_bore)."""
    x0 = np.zeros(5 if fit_bias else 3)
    sol = least_squares(_residuals, x0, args=(corrs, adapter, fit_bias), loss="soft_l1",
                        f_scale=f_scale_px / np.sqrt(np.mean([len(c["src_px"]) for c in corrs])),
                        x_scale=np.r_[np.ones(3) * 0.5, np.ones(len(x0) - 3)])
    rx, ry, rz = sol.x[:3]
    bn, be = (sol.x[3], sol.x[4]) if fit_bias else (0.0, 0.0)
    return dict(rx=rx, ry=ry, rz=rz, bias_n=bn, bias_e=be,
                rms_before_px=rms_px(corrs, adapter), rms_after_px=rms_px(corrs, adapter, rx, ry, rz, bn, be),
                R_bore=boresight(rx, ry, rz), success=bool(sol.success))


def solve_position(corr, adapter, R_bore=None):
    """Camera N/E offset (relative to the logged position) that best explains one frame's matches,
    holding attitude fixed. A more direct estimator than mapping one pixel through a homography."""
    R = adapter.R_nc(*corr["att"], R_bore)

    def f(t):
        uv, ok = ground_to_pixel(corr["ground_ne"] - t, corr["cam"], R, corr["h"])
        return np.where(ok[:, None], uv - corr["src_px"], 50.0).ravel()

    sol = least_squares(f, np.zeros(2), loss="soft_l1", f_scale=2.0)
    return sol.x, float(np.sqrt(np.mean(sol.fun ** 2)))
