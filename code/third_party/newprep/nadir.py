#!/usr/bin/env python3
"""
nadir.py - non-nadir -> nadir (orthorectification) for the ideaForge thermal UAV frames.
Single file, no project imports. Needs: numpy, opencv-python (>= 4.5), pandas.

Two input modes
---------------
1. RAW frames (default). The frame is exactly what the sensor saw, so the calibrated camera model
   (K + Brown distortion) maps every ground cell straight to a pixel.

     python nadir.py --images d1/images --meta d1/images/metadata.csv --out nadir_out

2. PROCESSED frames (e.g. MaDCoW-rect + CLAHE). MaDCoW moves pixels with its own non-projective,
   per-frame warp, so the processed image has no camera model of its own. The script needs, per
   frame, the map  M: processed pixel -> raw-sensor pixel. Ground cell -> sensor pixel comes from the
   calibrated model as in mode 1; then M^-1 sends it into the processed image, which is sampled.
   The geometry always comes from the raw calibration + metadata; the processed image only supplies
   the pixel values.

     # exact + fast: MaDCoW saved its maps as <maps>/<stem>.npz with arrays map_x, map_y
     python nadir.py --processed madcow_out --images d1/images --meta d1/images/metadata.csv \
                     --maps madcow_maps --out nadir_madcow

     # (with --maps, --images is optional: the raw frames are then only used for the comparison columns)

     # maps not saved: recover them from the processed + raw frame (about 1 s/frame)
     python nadir.py --processed madcow_out --images d1/images --meta d1/images/metadata.csv \
                     --out nadir_madcow --save-maps

   map_x/map_y convention = cv2.remap convention: processed(y, x) = raw(map_y[y, x], map_x[y, x]),
   i.e. exactly the two arrays you would pass to cv2.remap to produce the processed frame from the raw.
   Recovery (no saved maps):
     A  initial map: OpenCV undistortion (alpha 0 / 0.5 / 1) + affine ECC fit to the processed frame
     B  DIS optical flow between high-passed processed frame and raw frame warped by A, smoothed
        (sigma 2), composed:  M(x) = A(x + f(x))
     C  Newton inversion of M onto the sensor grid (round trip < 0.01 px)
   Check map_ncc_flow and ortho_vs_raw_ortho_ncc in results.csv: a low value flags a frame whose
   recovered map is doubtful. Saved maps avoid the issue entirely.

  python nadir.py --selftest

Per image it writes:
  ortho16/<name>.png    16-bit north-up nadir image (0 = no data)   <- use this downstream
  ortho8/<name>.png     contrast-stretched copy, for viewing only
  mask/<name>.png       255 = valid ground
  raw_ortho8/<name>.png (processed mode) the raw frame's ortho on the same grid, for comparison
  maps/<stem>.npz       (processed mode, --save-maps) recovered map_x/map_y, reusable with --maps
  results.csv           tilt, gsd (m/px), size, valid fraction, nadir pixel, n0_m/e0_m georeference
                        (+ map quality columns in processed mode)

Georeference: pixel (col, row) lies  n0_m - row*gsd  metres NORTH and  e0_m + col*gsd  metres EAST
of the point straight below the drone (that point is (nadir_col, nadir_row)).

Method (Kinnari, Verdoja & Kyrki 2021, arXiv 2103.14381, Sec. III-C)
---------------------------------------------------------------------
For every ground cell (north, east) of a north-up metric grid, on flat ground `alt` metres below
the drone:  ray V = (N, E, alt) in world NED  ->  camera frame  Xc = R^T V  ->  pixel via pinhole +
OpenCV Brown distortion (k1, k2, p1, p2, k3)  ->  sample the raw frame there (bilinear).

Conventions (problem statement; verified on all 500 d1 frames)
  world NED (x north, y east, z down) | attitude body FRD -> NED: R = Rz(yaw) Ry(pitch) Rx(roll)
  camera mount Rz(-90 deg) about the optical axis | camera frame OpenCV (x right, y down, z forward)
  output: row 0 = north, col 0 = west.  Angles may be 0..360 (pitch 352 = -8).

Settings (defaults chosen on the 500-frame evaluation):
  max_offnadir 55 deg  - rays further from vertical are dropped (barrel corners are ~57 deg off axis
                          and smear badly beyond this)
  canvas fitted to the footprint, anti-aliasing when the output is coarser than native,
  projection on a 4-px grid with bilinear remap tables (max error ~0.03 px).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np


# ------------------------------------------------------------------------------ rotations
def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float64)


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float64)


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)


R_MOUNT = Rz(-math.pi / 2)


def cam_to_ned(yaw, pitch, roll, boresight=(0.0, 0.0, 0.0)):
    """Rotation taking camera-frame vectors to NED (degrees in)."""
    y, p, r = map(math.radians, (yaw, pitch, roll))
    R = Rz(y) @ Ry(p) @ Rx(r) @ R_MOUNT
    bx, by, bz = map(math.radians, boresight)
    if bx or by or bz:
        R = R @ Rz(bz) @ Ry(by) @ Rx(bx)
    return R


# ------------------------------------------------------------------------------ camera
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

    def rays(self, uv):
        """(N,2) pixels -> (N,3) camera rays (z=1), distortion removed."""
        xy = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        return np.concatenate([xy, np.ones((len(xy), 1))], 1)

    def project(self, Xc):
        """(N,3) camera-frame points -> (N,2) pixels (Brown model), front mask."""
        z = Xc[:, 2]
        front = z > 1e-6
        zs = np.where(front, z, 1.0)
        x, y = Xc[:, 0] / zs, Xc[:, 1] / zs
        k1, k2, p1, p2, k3 = self.dist
        r2 = x * x + y * y
        rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        u = np.where(front, self.fx * xd + self.cx, -1e6)
        v = np.where(front, self.fy * yd + self.cy, -1e6)
        return np.stack([u, v], 1), front


# ------------------------------------------------------------------------------ geometry
def footprint(cam, R, h, max_offnadir):
    """Ground (north, east) points of all sensor rays within max_offnadir of vertical."""
    n = 80
    u, v = np.linspace(0, cam.width - 1, n), np.linspace(0, cam.height - 1, n)
    gu, gv = np.meshgrid(np.linspace(0, cam.width - 1, 2 * n), np.linspace(0, cam.height - 1, int(1.6 * n)))
    pts = np.concatenate([np.stack([u, np.zeros_like(u)], 1), np.stack([u, np.full_like(u, cam.height - 1)], 1),
                          np.stack([np.zeros_like(v), v], 1), np.stack([np.full_like(v, cam.width - 1), v], 1),
                          np.stack([gu.ravel(), gv.ravel()], 1)])
    d = cam.rays(pts) @ R.T
    ok = d[:, 2] / np.linalg.norm(d, axis=1) > math.cos(math.radians(max_offnadir))
    t = h / d[ok, 2]
    return t * d[ok, 0], t * d[ok, 1]


def _upsample(a, step, H, W):
    yy = (np.arange(H, dtype=np.float32) / step)[:, None] * np.ones((1, W), np.float32)
    xx = np.ones((H, 1), np.float32) * (np.arange(W, dtype=np.float32) / step)[None, :]
    return cv2.remap(a, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def build_maps(cam, R, h, n0, e0, gsd, H, W, max_offnadir=55.0, step=4):
    """Raw-pixel remap tables for an H x W north-up grid; pixel (0,0) centre at (n0, e0) m."""
    hs, ws = (H - 1) // step + 2, (W - 1) // step + 2
    rows, cols = np.arange(hs) * step, np.arange(ws) * step
    Ng = (n0 - rows * gsd)[:, None] * np.ones((1, ws))
    Eg = np.ones((hs, 1)) * (e0 + cols * gsd)[None, :]
    V = np.stack([Ng.ravel(), Eg.ravel(), np.full(Ng.size, float(h))], 1)
    uv, front = cam.project(V @ R)                       # V @ R == R^T V  (world -> camera)
    mu = _upsample(uv[:, 0].reshape(hs, ws).astype(np.float32), step, H, W)
    mv = _upsample(uv[:, 1].reshape(hs, ws).astype(np.float32), step, H, W)
    fr = _upsample(front.reshape(hs, ws).astype(np.float32), step, H, W) > 0.999
    r2 = ((n0 - np.arange(H) * gsd) ** 2)[:, None] + ((e0 + np.arange(W) * gsd) ** 2)[None, :]
    return mu, mv, fr & (r2 < (h * math.tan(math.radians(max_offnadir))) ** 2)


def to_nadir(img, cam, yaw, pitch, roll, alt, gsd=None, max_offnadir=55.0, antialias=True,
             boresight=(0.0, 0.0, 0.0), max_size=2048, src_map=None):
    """Main function. Returns dict(ortho, mask, gsd, shape, nadir_px, n0, e0, tilt_deg, valid_frac).

    src_map: None when `img` is the raw sensor frame. For a processed frame (e.g. MaDCoW) pass
             (ix, iy, iv) from invert_map(): for every raw-sensor pixel its (x, y) position in `img`
             and a validity mask. Ground -> sensor pixel is computed exactly as for raw frames, then
             sent through (ix, iy) into `img`.
    """
    h = max(float(alt), 1.0)
    R = cam_to_ned(yaw, pitch, roll, boresight)
    native = h / cam.f
    gsd = float(gsd) if gsd else native
    N, E = footprint(cam, R, h, max_offnadir)
    if len(N) < 8:
        return None
    nmax, nmin, emin, emax = N.max(), N.min(), E.min(), E.max()
    Ho, Wo = int(math.ceil((nmax - nmin) / gsd)), int(math.ceil((emax - emin) / gsd))
    if max(Ho, Wo) > max_size:
        gsd = max(nmax - nmin, emax - emin) / max_size
        Ho, Wo = int(math.ceil((nmax - nmin) / gsd)), int(math.ceil((emax - emin) / gsd))
    Ho, Wo = max(Ho, 16), max(Wo, 16)
    k = max(1, min(int(math.ceil(gsd / native - 0.25)), 8)) if antialias else 1   # render k x finer
    rg, H, W = gsd / k, Ho * k, Wo * k
    n0, e0 = nmax - 0.5 * rg, emin + 0.5 * rg
    mu, mv, ok = build_maps(cam, R, h, n0, e0, rg, H, W, max_offnadir)
    valid = ok & (mu >= 2) & (mu <= cam.width - 3) & (mv >= 2) & (mv <= cam.height - 3)
    if src_map is not None:                                     # sensor pixel -> processed-image pixel
        ix, iy, iv = src_map
        px, py = _remap(ix, mu, mv), _remap(iy, mu, mv)
        inside = _remap(iv.astype(np.float32), mu, mv, 0) > 0.999
        Hs, Ws = img.shape[:2]
        valid &= inside & (px >= 0) & (px <= Ws - 1) & (py >= 0) & (py <= Hs - 1)
        mu, mv = px, py
    ortho = cv2.remap(img.astype(np.float32), mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ortho[~valid] = 0
    if k > 1:                                                   # anti-aliased k x k box average
        vf = valid.astype(np.float32)
        num = cv2.resize(ortho * vf, (Wo, Ho), interpolation=cv2.INTER_AREA)
        den = cv2.resize(vf, (Wo, Ho), interpolation=cv2.INTER_AREA)
        valid = den > 0.98
        ortho = np.where(valid, num / np.maximum(den, 1e-6), 0).astype(np.float32)
        H, W = Ho, Wo
        n0, e0 = nmax - 0.5 * gsd, emin + 0.5 * gsd
    return dict(ortho=ortho, mask=valid, gsd=gsd, shape=(H, W), nadir_px=(-e0 / gsd, n0 / gsd), n0=n0, e0=e0,
                tilt_deg=math.degrees(math.acos(np.clip(R[2, 2], -1, 1))), valid_frac=float(valid.mean()))


def to8(img, mask):
    v = img[mask] if mask.any() else img.ravel()
    lo, hi = np.percentile(v, [1, 99])
    out = np.clip((img - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    out[~mask] = 0
    return out


# ------------------------------------------------------------------------------ processed (MaDCoW) input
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


def invert_map(mx, my, sw, sh, iters=30, tol=0.01):
    """Step C: processed -> sensor map  ->  sensor -> processed map on the sw x sh sensor grid.
    Newton iterations with the map's own Jacobian, started from a least-squares affine fit.
    Returns ix, iy (float32, sensor-sized) and a validity mask (converged and inside the processed frame)."""
    Hp, Wp = mx.shape
    mx, my = mx.astype(np.float32), my.astype(np.float32)
    jxx, jxy = np.gradient(mx, axis=1), np.gradient(mx, axis=0)      # d mx / dx, d mx / dy
    jyx, jyy = np.gradient(my, axis=1), np.gradient(my, axis=0)
    sy, sx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    yy, xx = np.mgrid[0:Hp:4, 0:Wp:4]
    fin = np.isfinite(mx[::4, ::4]) & np.isfinite(my[::4, ::4])
    S = np.stack([mx[::4, ::4][fin], my[::4, ::4][fin], np.ones(fin.sum())], 1)
    coef, *_ = np.linalg.lstsq(S, np.stack([xx[fin], yy[fin]], 1).astype(np.float64), rcond=None)
    x = (coef[0, 0] * sx + coef[1, 0] * sy + coef[2, 0]).astype(np.float32)
    y = (coef[0, 1] * sx + coef[1, 1] * sy + coef[2, 1]).astype(np.float32)
    for _ in range(iters):
        x, y = np.clip(x, 0, Wp - 1), np.clip(y, 0, Hp - 1)
        rx = sx - cv2.remap(mx, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ry = sy - cv2.remap(my, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a = cv2.remap(jxx, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b = cv2.remap(jxy, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        c = cv2.remap(jyx, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        d = cv2.remap(jyy, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        det = a * d - b * c
        det = np.where(np.abs(det) < 1e-6, 1e-6, det)
        dx, dy = (d * rx - b * ry) / det, (-c * rx + a * ry) / det
        n = np.maximum(np.hypot(dx, dy) / 5.0, 1.0)                  # cap the step at 5 px
        x, y = x + dx / n, y + dy / n
    rx = sx - _remap(mx, x, y)
    ry = sy - _remap(my, x, y)
    ok = (np.hypot(rx, ry) < tol) & (x >= 0) & (x <= Wp - 1) & (y >= 0) & (y <= Hp - 1)
    return x.astype(np.float32), y.astype(np.float32), ok


def processed_to_nadir(proc, raw, cam, yaw, pitch, roll, alt, maps=None, **kw):
    """Orthorectify a processed (e.g. MaDCoW) frame. maps = (map_x, map_y) processed -> sensor if MaDCoW
    saved them; otherwise they are recovered from `raw` (steps A-C). `raw` may be None when maps are given.
    Pixels equal to 0 in `proc` (outside MaDCoW's mask) are treated as no data.
    Returns (res, raw_res, info, (map_x, map_y)); raw_res is the raw frame's ortho on the same grid (or None)."""
    info = {}
    if maps is None:
        if raw is None:
            raise ValueError("processed frame without saved maps needs the raw frame")
        mx, my, info["map_ncc_init"] = init_map(proc, raw, cam)
        mx, my, fmag = refine_map(proc, raw, mx, my)
        inside = _map_inside(mx, my, cam)
        info.update(map_source="recovered", flow_median_px=float(np.median(fmag[inside])),
                    flow_p95_px=float(np.percentile(fmag[inside], 95)))
    else:
        mx, my = (np.asarray(m, np.float32) for m in maps)
        if mx.shape != proc.shape[:2]:
            raise ValueError(f"map shape {mx.shape} != processed frame shape {proc.shape[:2]}")
        info["map_source"] = "saved"
    if raw is not None:
        info["map_ncc_flow" if maps is None else "map_ncc"] = map_ncc(proc, raw, mx, my, cam)
    ix, iy, iv = invert_map(mx, my, cam.width, cam.height)
    data = (np.asarray(proc) > 0).astype(np.float32)                      # MaDCoW's own no-data pixels
    iv = iv & (_remap(data, ix, iy, 0) > 0.999)
    res = to_nadir(proc, cam, yaw, pitch, roll, alt, src_map=(ix, iy, iv), **kw)
    if res is None or raw is None:
        return res, None, info, (mx, my)
    kw = {k: v for k, v in kw.items() if k != "gsd"}
    raw_res = to_nadir(raw, cam, yaw, pitch, roll, alt, gsd=res["gsd"], **kw)     # same grid
    both = res["mask"] & raw_res["mask"]
    info["ortho_vs_raw_ortho_ncc"] = _ncc(res["ortho"], raw_res["ortho"], both) if both.any() else float("nan")
    return res, raw_res, info, (mx, my)


# ------------------------------------------------------------------------------ self-test
def _render(tex, cam, R, h):
    """Synthetic raw frame of texture `tex` (1 px = 1 m, centred below the drone)."""
    half = tex.shape[0] // 2
    uu, vv = np.meshgrid(np.arange(cam.width), np.arange(cam.height))
    d = cam.rays(np.stack([uu.ravel(), vv.ravel()], 1)) @ R.T
    t = h / d[:, 2]
    return cv2.remap(tex, (t * d[:, 1] + half - 0.5).reshape(cam.height, cam.width).astype(np.float32),
                     (half - t * d[:, 0] - 0.5).reshape(cam.height, cam.width).astype(np.float32), cv2.INTER_LINEAR)


def _score(tex, res, tone=None):
    """NCC of an ortho result against the true ground texture (through `tone`, if given) on its eroded mask."""
    half = tex.shape[0] // 2
    H, W = res["shape"]; g = res["gsd"]
    Ng = (res["n0"] - np.arange(H) * g)[:, None] * np.ones((1, W))
    Eg = np.ones((H, 1)) * (res["e0"] + np.arange(W) * g)[None, :]
    gt = cv2.remap(tex, (Eg + half - 0.5).astype(np.float32), (half - Ng - 0.5).astype(np.float32), cv2.INTER_LINEAR)
    m = cv2.erode(res["mask"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return _ncc(res["ortho"], tone(gt) if tone else gt, m)


def _fake_madcow(raw, cam, rng):
    """A MaDCoW-like processed frame: undistortion to a rectangle + a smooth non-projective warp
    (up to ~3 px) + a CLAHE-like (non-linear) tone change. Returns (processed, map_x, map_y, tone)."""
    Kn, _ = cv2.getOptimalNewCameraMatrix(cam.K, cam.dist, (cam.width, cam.height), 0.3, (cam.width, cam.height))
    mx, my = cv2.initUndistortRectifyMap(cam.K, cam.dist, None, Kn, (cam.width, cam.height), cv2.CV_32FC1)
    w = [cv2.GaussianBlur(rng.standard_normal((cam.height, cam.width)).astype(np.float32), (0, 0), 40) for _ in "xy"]
    w = [3.0 * a / np.abs(a).max() for a in w]
    yy, xx = np.mgrid[0:cam.height, 0:cam.width].astype(np.float32)
    mx = cv2.remap(mx, xx + w[0], yy + w[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    my = cv2.remap(my, xx + w[0], yy + w[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    p = _remap(raw, mx, my, 0)
    lo, hi = np.percentile(p, [1, 99])
    tone = lambda v: np.sqrt(np.clip((v - lo) / (hi - lo), 0, 1)) * 65535     # tone change
    return tone(p).astype(np.float32), mx, my, tone


def selftest():
    """Render a synthetic ground through the camera at several attitudes, convert back, compare.
    Part 2 does the same through a synthetic MaDCoW-like warp (saved maps and recovered maps)."""
    rng = np.random.default_rng(0)
    n = 2400
    tex = sum(w * cv2.GaussianBlur(rng.standard_normal((n, n)).astype(np.float32), (0, 0), s)
              for s, w in ((60, 30.0), (20, 10.0), (6, 3.0)))
    ok_all = True
    f = 160 / math.tan(math.radians(46))
    print("Raw frames")
    for yaw, p, r, h, dist in ((0, 0, 0, 500, 0), (70, -15, 20, 500, 0), (200, 25, 35, 800, 0), (40, -10, 25, 600, -0.12)):
        cam = Camera(f, f, 159.5, 127.5, [dist, 0.02 if dist else 0, 0, 0, 0])
        R = cam_to_ned(yaw, p, r)
        res = to_nadir(_render(tex, cam, R, h), cam, yaw, p, r, h)
        c = _score(tex, res)
        ok_all &= c > 0.99
        print(f"[{'PASS' if c > 0.99 else 'FAIL'}] yaw {yaw:3d} pitch {p:4d} roll {r:3d} h {h} dist {dist:+.2f}  NCC={c:.4f}")

    print("Processed (MaDCoW-like) frames, d1-like lens k1 -0.257 k2 0.048")
    tex2 = cv2.GaussianBlur(tex, (0, 0), 1.0)
    for yaw, p, r, h in ((30, -8, 6, 300), (250, 9, -10, 150), (120, -14, 12, 350)):
        cam = Camera(200.27, 200.20, 158.88, 131.69, [-0.257, 0.048, 0.00012, 0.00147, 0.0])
        R = cam_to_ned(yaw, p, r)
        raw = _render(tex2, cam, R, h)
        proc, tmx, tmy, tone = _fake_madcow(raw, cam, rng)
        t = time.perf_counter()
        res_s, _, info_s, _ = processed_to_nadir(proc, raw, cam, yaw, p, r, h, maps=(tmx, tmy))
        ts = time.perf_counter() - t
        t = time.perf_counter()
        res_r, _, info_r, (rmx, rmy) = processed_to_nadir(proc, raw, cam, yaw, p, r, h)
        tr = time.perf_counter() - t
        c_s, c_r = _score(tex2, res_s, tone), _score(tex2, res_r, tone)
        inside = _map_inside(tmx, tmy, cam)
        err = np.hypot(rmx - tmx, rmy - tmy)[inside]
        ok = c_s > 0.99 and c_r > 0.99 and np.median(err) < 0.5
        ok_all &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] yaw {yaw:3d} pitch {p:4d} roll {r:3d} h {h}  "
              f"saved maps NCC={c_s:.4f} ({ts*1000:.0f} ms) | recovered NCC={c_r:.4f} ({tr*1000:.0f} ms), "
              f"map error median {np.median(err):.3f} px P95 {np.percentile(err, 95):.3f} px, "
              f"vs raw ortho {info_r['ortho_vs_raw_ortho_ncc']:.4f}")
    print("ALL PASS" if ok_all else "SOME TESTS FAILED")
    return 0 if ok_all else 1


# ------------------------------------------------------------------------------ batch CLI
def main():
    ap = argparse.ArgumentParser(description="Non-nadir -> nadir for thermal UAV frames")
    ap.add_argument("--images", type=Path, help="folder with the raw 16-bit frames")
    ap.add_argument("--meta", type=Path, help="metadata.csv (filename, alt, yaw, pitch, roll, cam_fx..cam_p2)")
    ap.add_argument("--out", type=Path, default=Path("nadir_out"))
    ap.add_argument("--processed", type=Path, default=None,
                    help="folder with processed frames (e.g. MaDCoW-rect + CLAHE), same file names as the raw "
                         "frames; --images then gives the raw frames")
    ap.add_argument("--maps", type=Path, default=None,
                    help="folder with <stem>.npz (map_x, map_y: processed pixel -> raw pixel, cv2.remap "
                         "convention) saved by the MaDCoW step; frames without one are recovered")
    ap.add_argument("--save-maps", action="store_true", help="write recovered maps to <out>/maps/<stem>.npz")
    ap.add_argument("--gsd", type=float, default=None, help="output m/px (default native alt/f)")
    ap.add_argument("--max-offnadir", type=float, default=55.0)
    ap.add_argument("--no-antialias", action="store_true")
    ap.add_argument("--boresight", type=float, nargs=3, default=(0, 0, 0), metavar=("RX", "RY", "RZ"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.meta or not (a.images or (a.processed and a.maps)):
        ap.error("--meta and --images are required (or --processed with --maps; or --selftest)")
    import pandas as pd
    df = pd.read_csv(a.meta)
    mode_proc = a.processed is not None
    subs = ["ortho16", "ortho8", "mask"] + (["raw_ortho8"] if mode_proc else []) + \
           (["maps"] if mode_proc and a.save_maps else [])
    for sub in subs:
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in df.iterrows():
        p = (a.images / row["filename"]) if a.images else Path(row["filename"])
        have_raw = a.images is not None and p.exists()
        if mode_proc:
            q = a.processed / row["filename"]
            if not q.exists():
                cand = sorted(a.processed.glob(Path(row["filename"]).stem + ".*"))
                q = cand[0] if cand else q
            have_map = a.maps is not None and (a.maps / f"{p.stem}.npz").exists()
            if not (q.exists() and (have_raw or have_map)):
                continue
        elif not have_raw:
            continue
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED) if have_raw else None
        cam = Camera.from_row(row, *(img.shape[1::-1] if img is not None else (320, 256)))
        kw = dict(gsd=a.gsd, max_offnadir=a.max_offnadir, antialias=not a.no_antialias,
                  boresight=tuple(a.boresight))
        t = time.perf_counter()
        info = {}
        if mode_proc:
            proc = cv2.imread(str(q), cv2.IMREAD_UNCHANGED)
            if proc.ndim == 3:
                proc = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
            maps = None
            if a.maps is not None and (a.maps / f"{p.stem}.npz").exists():
                z = np.load(a.maps / f"{p.stem}.npz")
                maps = (z["map_x"], z["map_y"])
            res, raw_res, info, (mx, my) = processed_to_nadir(proc, img, cam, row["yaw"], row["pitch"],
                                                              row["roll"], row["alt"], maps=maps, **kw)
        else:
            res = to_nadir(img, cam, row["yaw"], row["pitch"], row["roll"], row["alt"], **kw)
        ms = (time.perf_counter() - t) * 1000
        if res is None:
            continue
        stem = p.stem
        cv2.imwrite(str(a.out / "ortho16" / f"{stem}.png"), np.clip(res["ortho"], 0, 65535).astype(np.uint16))
        cv2.imwrite(str(a.out / "ortho8" / f"{stem}.png"), to8(res["ortho"], res["mask"]))
        cv2.imwrite(str(a.out / "mask" / f"{stem}.png"), res["mask"].astype(np.uint8) * 255)
        if mode_proc:
            if raw_res is not None:
                cv2.imwrite(str(a.out / "raw_ortho8" / f"{stem}.png"), to8(raw_res["ortho"], raw_res["mask"]))
            if a.save_maps and info.get("map_source") == "recovered":
                np.savez_compressed(a.out / "maps" / f"{stem}.npz", map_x=mx, map_y=my)
        rows.append(dict(filename=row["filename"], alt=row["alt"], tilt_deg=res["tilt_deg"], gsd=res["gsd"],
                         width=res["shape"][1], height=res["shape"][0], valid_frac=res["valid_frac"],
                         nadir_col=res["nadir_px"][0], nadir_row=res["nadir_px"][1], n0_m=res["n0"], e0_m=res["e0"],
                         lat_nadir=row.get("lat_sc"), lon_nadir=row.get("lon_sc"), **info, ms=ms))
    out = pd.DataFrame(rows)
    order = ["map_source", "map_ncc", "map_ncc_init", "map_ncc_flow", "flow_median_px", "flow_p95_px",
             "ortho_vs_raw_ortho_ncc"]
    cols = [c for c in out.columns if c not in order + ["ms"]] + [c for c in order if c in out.columns] + ["ms"]
    out[cols].to_csv(a.out / "results.csv", index=False) if rows else out.to_csv(a.out / "results.csv", index=False)
    if rows:
        print(f"{len(rows)} frames -> {a.out}  (mean {np.mean([r['ms'] for r in rows]):.1f} ms/frame)")
    else:
        print("no frames processed - check --images / --processed / --meta file names")


if __name__ == "__main__":
    main()
