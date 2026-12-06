"""Refine the camera pose: the position (N, E, height) and small tilt correction that best explain matched pairs.

The pairs are photo pixel <-> map point matches. The reported tilt acts as a soft prior, so weak matches cannot pull
the answer far.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from high_alt.image_proc.photo.camera import Camera
from high_alt.image_proc.photo.geometry import boresight


def refine_pose(src_px, ground_ne, cam: Camera, R_nc0: np.ndarray, pos0_ne, h0: float,
                ground_z=None, prior_deg: float = 3.0, prior_h_frac: float = 0.15,
                f_scale_px: float = 2.0, min_points: int = int(__import__("os").environ.get("PPT_REFINE_MIN_BLOCKS", "18"))):
    """Fit the pose to the matches; return dict(ne, h, d_angles_deg, rms_px, n, ok, ...), or None for too few points.

    The dict also holds the fixed-tilt results rms_fixed_px, ne_fixed and h_fixed.

    src_px     : (n, 2) pixels in the original (distorted) photo
    ground_ne  : (n, 2) matched map points, metres in the map's local frame
    R_nc0      : camera->NED rotation from the reported attitude
    pos0_ne    : starting guess for the camera position (for example the PPT answer)
    h0         : starting guess for the camera height above the ground at ground_z = 0
    ground_z   : (n,) ground heights (m, up) of the matched points relative to the same datum; default 0
    prior_deg  : how strongly the reported tilt is trusted (1 sigma, degrees)
    """
    src_px = np.asarray(src_px, float)
    g = np.asarray(ground_ne, float)
    n = len(g)
    if n < min_points:
        return None
    gz = np.zeros(n) if ground_z is None else np.asarray(ground_z, float)
    scale_px = np.sqrt(n)  # Keeps the prior comparable to the sum over all points

    def residuals(x):
        R = R_nc0 @ boresight(*x[:3])
        cam_pos = np.array([x[3], x[4], -x[5]])           # NED; height x[5] above datum
        p = np.column_stack([g, -gz]) - cam_pos            # NED vectors camera -> ground point
        uv, ok = cam.project(p @ R)
        r = np.where(ok[:, None], uv - src_px, 50.0).ravel()
        prior = np.r_[x[:3] / prior_deg, (x[5] - h0) / (prior_h_frac * h0)] * f_scale_px * scale_px
        return np.r_[r, prior]

    def med_rms(fun):
        r = fun[: 2 * n].reshape(-1, 2)
        return float(np.sqrt(np.median((r ** 2).sum(1))))

    # Stage 1: tilt fixed at the readings; position and height free.
    def residuals_fixed(y):
        return residuals(np.r_[0.0, 0.0, 0.0, y])

    y0 = np.r_[pos0_ne[0], pos0_ne[1], h0]
    fix = least_squares(residuals_fixed, y0, loss="soft_l1", f_scale=f_scale_px, x_scale=np.r_[5.0, 5.0, 5.0])
    # Stage 2: tilt free, with the readings as a soft prior.
    x0 = np.r_[0.0, 0.0, 0.0, fix.x]
    sol = least_squares(residuals, x0, loss="soft_l1", f_scale=f_scale_px,
                        x_scale=np.r_[0.5, 0.5, 0.5, 5.0, 5.0, 5.0])
    return dict(ne=sol.x[3:5].copy(), h=float(sol.x[5]), d_angles_deg=sol.x[:3].copy(),
                rms_px=med_rms(sol.fun), rms_fixed_px=med_rms(fix.fun), ne_fixed=fix.x[:2].copy(),
                h_fixed=float(fix.x[2]), n=n, ok=bool(sol.success))
