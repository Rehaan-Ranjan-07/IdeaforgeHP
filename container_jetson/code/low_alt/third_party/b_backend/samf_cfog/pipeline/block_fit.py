"""Where would the blocks put the drone? Position estimates from the per-block shifts (logging / offline test; no answer uses them yet).

Every used block of the evidence test (pipeline.locate._block_sig -> ppt.dense.block_agreement with detail=True) gives the shift s_i = (sx, sy) of the WHOLE frame that
this block alone implies (map-window pixels), at the block's centre p_i = (px, py) relative to the drone pixel (turned-frame pixels). The whole-frame answer is one
shift for the drone pixel. If the flattened frame is slightly wrong (tilt, height, yaw), s_i varies smoothly with p_i, so a low-order model s(p) = t + M p fitted to the AGREEING
blocks gives the shift t at p = 0, the drone pixel. Estimators (all from the image only; the truth is never used):

  whole    the whole-frame shift (the current answer)
  median   the per-component median of the agreeing blocks' shifts
  affine   least squares, s(p) = t + A p (A a 2 x 2 matrix; 6 unknowns, 2 equations per block): needs >= 4 agreeing blocks
  sim      least squares, s(p) = t + k p + theta J p (a scale k and a turn theta about the drone pixel; 4 unknowns): needs >= 3 agreeing blocks

affine and sim carry their own standard error at the drone pixel (from the residuals); ok = the standard error is below the scoring tolerance tol_px (the guard that
stops an extrapolation from a one-sided set of blocks being used).
"""
from __future__ import annotations

import numpy as np


def _pos(t, uav, de0, dn0, g, n):
    """Drone position (map metres) for a shift t of the drone pixel in the check's map window: the same formula as locate._check."""
    return (float(de0 + (uav[0] + t[0] - (n - 1) / 2.0) * g), float(dn0 - (uav[1] + t[1] - (n - 1) / 2.0) * g))


def _ls(X, y):
    X, y = np.asarray(X, float), np.asarray(y, float)
    XtX = X.T @ X
    if np.linalg.cond(XtX) > 1e10:
        return None
    inv = np.linalg.inv(XtX)
    coef = inv @ X.T @ y
    r = y - X @ coef
    return coef, float(r @ r), inv


def estimators(detail, whole_shift, tol_px, uav, de0, dn0, g, n):
    """detail = [(px, py, sx, sy, agree, score)]; whole_shift = (dx, dy). -> dict of positions (map metres), JSON-ready."""
    pos = lambda t: _pos(t, uav, de0, dn0, g, n)
    D = np.array([[d[0], d[1], d[2], d[3], float(d[4]), d[5]] for d in detail], float).reshape(-1, 6)
    ag = D[D[:, 4] > 0.5]
    out = dict(whole=pos(whole_shift), n_use=int(len(D)), n_agree=int(len(ag)), tol_px=float(tol_px), g=float(g),
               median=None, affine=None, sim=None)
    if not len(ag):
        return out
    out["median"] = pos((float(np.median(ag[:, 2])), float(np.median(ag[:, 3]))))
    px, py, sx, sy = ag[:, 0], ag[:, 1], ag[:, 2], ag[:, 3]
    m = len(ag)
    if m >= 4:                                                    # affine: 3 unknowns per component
        X = np.column_stack([np.ones(m), px, py])
        fx, fy = _ls(X, sx), _ls(X, sy)
        if fx and fy:
            se = float(np.hypot(np.sqrt(fx[1] / (m - 3) * fx[2][0, 0]), np.sqrt(fy[1] / (m - 3) * fy[2][0, 0])))
            t = (float(fx[0][0]), float(fy[0][0]))
            out["affine"] = dict(pos=pos(t), t_px=t, se_px=se, ok=bool(se <= tol_px), A=[float(v) for v in (fx[0][1], fx[0][2], fy[0][1], fy[0][2])])
    if m >= 3:                                                    # similarity about the drone pixel: x: tx + k px - th py ; y: ty + k py + th px
        X = np.zeros((2 * m, 4))
        X[:m, 0], X[:m, 2], X[:m, 3] = 1.0, px, -py
        X[m:, 1], X[m:, 2], X[m:, 3] = 1.0, py, px
        f = _ls(X, np.concatenate([sx, sy]))
        if f:
            dof = 2 * m - 4
            se = float(np.hypot(np.sqrt(f[1] / dof * f[2][0, 0]), np.sqrt(f[1] / dof * f[2][1, 1])))
            t = (float(f[0][0]), float(f[0][1]))
            out["sim"] = dict(pos=pos(t), t_px=t, se_px=se, ok=bool(se <= tol_px), k=float(f[0][2]), theta=float(f[0][3]))
    return out
