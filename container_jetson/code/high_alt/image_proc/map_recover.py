"""Fallback when MaDCoW's own warp map is missing or unusable: recover the processed -> sensor map from the frames (DIS).

Normal case (always, today): MaDCoW's warper keeps map_x / map_y and they are used as is; this module is not involved.
Fallback: init_map (OpenCV undistortion at alpha 0 / 0.5 / 1, each refined by an affine ECC fit, best NCC) then refine_map
(DIS optical flow between the processed frame and the raw frame warped by that map). The functions below are copied verbatim
from newprep/nadir.py (madcow_saved_maps.zip: steps A and B of processed_to_nadir); only maps_or_recover() is new.
"""
from __future__ import annotations

import cv2
import numpy as np


class Camera:
    def __init__(self, fx, fy, cx, cy, dist, width=320, height=256):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.dist = np.asarray(dist, np.float64)          # k1, k2, p1, p2, k3 (OpenCV order)
        self.width, self.height = int(width), int(height)

    @classmethod
    def from_row(cls, row, width=320, height=256):
        g = lambda k: float(row[k]) if k in row and row[k] == row[k] else 0.0
        return cls(g("cam_fx"), g("cam_fy"), g("cam_cx"), g("cam_cy"),
                   [g("cam_k1"), g("cam_k2"), g("cam_p1"), g("cam_p2"), g("cam_k3")], width, height)

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], np.float64)

    @property
    def f(self):
        return 0.5 * (self.fx + self.fy)


def _remap(src, mx, my, border=-1e6):
    return cv2.remap(np.ascontiguousarray(src, np.float32), np.ascontiguousarray(mx, np.float32),
                     np.ascontiguousarray(my, np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=float(border))


def _hp8(img, sigma=6.0):
    """High-pass + robust stretch to uint8: removes the intensity differences CLAHE/denoising add."""
    f = img.astype(np.float32)
    hp = f - cv2.GaussianBlur(f, (0, 0), sigma)
    lo, hi = np.percentile(hp, [1, 99])
    return np.clip((hp - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def _ncc(a, b, m=None):
    a, b = a.astype(np.float64), b.astype(np.float64)
    if m is not None:
        a, b = a[m], b[m]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def _map_inside(mx, my, cam, margin=1):
    m = (mx >= margin) & (mx <= cam.width - 1 - margin) & (my >= margin) & (my <= cam.height - 1 - margin)
    return cv2.erode(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0     # skip high-pass border ringing


def map_ncc(proc, raw, mx, my, cam):
    """High-pass NCC between the processed frame and the raw frame warped through (mx, my)."""
    return _ncc(_hp8(proc), _hp8(_remap(raw, mx, my, 0)), _map_inside(mx, my, cam))


def init_map(proc, raw, cam):
    """Step A: approximate processed -> sensor map without knowing how `proc` was made.
    Candidates: OpenCV undistortion at alpha 0 / 0.5 / 1, each refined by an affine ECC fit."""
    Hp, Wp = proc.shape[:2]
    yy, xx = np.mgrid[0:Hp, 0:Wp].astype(np.float32)
    P = _hp8(proc).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    best = (-2.0, None, None)
    for alpha in (0.0, 0.5, 1.0):
        Kn, _ = cv2.getOptimalNewCameraMatrix(cam.K, cam.dist, (cam.width, cam.height), alpha, (Wp, Hp))
        mx, my = cv2.initUndistortRectifyMap(cam.K, cam.dist, None, Kn, (Wp, Hp), cv2.CV_32FC1)
        A = np.eye(2, 3, dtype=np.float32)
        try:                                                    # finds A with  warped(A x) ~ proc(x)
            _, A = cv2.findTransformECC(P, _hp8(_remap(raw, mx, my, 0)).astype(np.float32), A,
                                        cv2.MOTION_AFFINE, crit, None, 5)
        except cv2.error:
            pass
        ax = A[0, 0] * xx + A[0, 1] * yy + A[0, 2]
        ay = A[1, 0] * xx + A[1, 1] * yy + A[1, 2]
        mx2 = cv2.remap(mx, ax, ay, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        my2 = cv2.remap(my, ax, ay, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        c = map_ncc(proc, raw, mx2, my2, cam)
        if c > best[0]:
            best = (c, mx2, my2)
    return best[1], best[2], best[0]


def refine_map(proc, raw, mx, my, sigma=2.0):
    """Step B: DIS optical flow fixes what A missed.  proc(x) ~ raw(M(x)),  M(x) = A(x + f(x))."""
    Hp, Wp = proc.shape[:2]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = dis.calc(_hp8(proc), _hp8(_remap(raw, mx, my, 0)), None)
    fx = cv2.GaussianBlur(f[..., 0], (0, 0), sigma)
    fy = cv2.GaussianBlur(f[..., 1], (0, 0), sigma)
    yy, xx = np.mgrid[0:Hp, 0:Wp].astype(np.float32)
    Mx = cv2.remap(mx, xx + fx, yy + fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    My = cv2.remap(my, xx + fx, yy + fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return Mx, My, np.hypot(fx, fy)


# Sanity gate on a recovered map: NCC between the processed frame and the raw frame warped by it. Chosen, not tuned for
# accuracy: on 12 Dahisar frames (6 Dec) the recoveries that matched MaDCoW's true map (median error 0.17-0.23 px) had
# NCC 0.83-0.92 and the one that failed (median error 21 px) had 0.09; 0.5 sits between them.
MIN_RECOVER_NCC = 0.5


def maps_usable(mx, my, shape, valid=None):
    """MaDCoW's map is usable iff it exists, has the processed frame's shape and is finite on >= 50 % of the valid area."""
    if mx is None or my is None:
        return False
    mx, my = np.asarray(mx), np.asarray(my)
    if mx.shape != tuple(shape[:2]) or my.shape != tuple(shape[:2]):
        return False
    v = np.ones(mx.shape, bool) if valid is None else np.asarray(valid, bool)
    if not v.any():
        return False
    fin = np.isfinite(mx) & np.isfinite(my)
    return float(fin[v].mean()) >= 0.5


def maps_or_recover(mx, my, proc, raw, meta, valid=None):
    """(map_x, map_y, source): MaDCoW's own map when usable ('saved'), else the DIS-recovered map ('recovered').
    proc: the processed (MaDCoW) frame, raw: the raw 16-bit sensor frame (same as fed to the chain), meta: the metadata row."""
    if maps_usable(mx, my, np.shape(proc), valid):
        return np.asarray(mx, np.float32), np.asarray(my, np.float32), "saved"
    raw = np.asarray(raw, np.float32)
    if raw.ndim == 3:
        raw = raw[..., 0]
    cam = Camera.from_row(meta, raw.shape[1], raw.shape[0])
    p = np.where(np.isfinite(proc), proc, 0).astype(np.float32)
    rx, ry, _ = init_map(p, raw, cam)
    rx, ry, _ = refine_map(p, raw, rx, ry)
    ncc = map_ncc(p, raw, rx, ry, cam)
    if not ncc >= MIN_RECOVER_NCC:          # a wrong map would shift the answer by tens of metres: refuse the frame instead
        raise RuntimeError(f"MaDCoW warp map unusable and its DIS recovery failed (NCC {ncc:.3f} < {MIN_RECOVER_NCC})")
    return rx.astype(np.float32), ry.astype(np.float32), "recovered"
