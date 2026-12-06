# low_alt 1.1.0 (2026-12-04). Copy of high_alt/image_proc/tirpp/madcow_np.py; only the imports differ (test_low_alt_copies_in_sync).
"""MaDCoW without torch: same algorithm, same energies, same optimiser, same float64 precision as madcow.py.

Drop-in for madcow.MaDCoWWarper (same constructor, prepare(), undistort(), mask / map_x / map_y / log). What changed,
and why it is the same computation:

1. Autograd -> hand-written gradients. Every energy term of madcow.py (conformal Eq. 2, smoothness, DVC, lines
   Eqs. 4-5, centre anchor, rectangle sides, and the ROI similarity fit of Section 4.1) has its exact analytic
   gradient below, checked against torch.autograd (see scripts in the PR / tests). The energies are evaluated with the
   same expressions in the same order as madcow.py.
2. torch.optim.LBFGS(strong_wolfe) -> lbfgs_np.lbfgs, a line-by-line port (same decisions, same stopping rules),
   including torch's fused multiply-add rounding of p.add_(d, alpha=t) when exact_fma=True.
3. Per-camera precomputation (sensor rays, view-sphere mesh, rectilinear helper, border samples, anchor) is cached
   and shared by every warper of the same camera: it does not depend on the frame, so the arrays are bit-identical.
4. _build_maps builds the triangle list / vertex tables with array indexing instead of Python loops (bit-identical:
   same values, same triangle order, same cv2.fillConvexPoly calls).

Two numerics modes:
- numerics=TorchNumerics(...) ("auto" picks the Jetson's on aarch64): bit-identical to madcow.py on that torch
  build. _main_problem_exact / _roi_problem_exact evaluate every operation as torch does: cascade sums with the
  build's vector width, the BLAS ddot_/daxpy_ torch links (via ctypes), autograd's per-node derivative formulas and
  its engine's accumulation order, CrossKernel's FMA contraction, and torch's 0-d tensor Python semantics in L-BFGS
  (number / tensor = reciprocal * number). See torch_numerics.py. Verified: x86 against the local torch (tests),
  aarch64 against the Jetson wheel under qemu cortex-a78ae (tests/jetson/).
- numerics=None (default off aarch64): NumPy's own rounding (pairwise sums, numpy dot): faster, and within the
  torch warp's own 1-ulp sensitivity (tests/high_alt/test_madcow_np.py), but not bit-identical.

Version 7.1.0 (2026-12-04). Target: Python 3.10, numpy 1.26.4, OpenCV 4.10.0.84.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from cv2 import remap                                  # low_alt: OpenCV 4.10 remap, as the vendored tirpp/madcow.py
from tirpp.geometry import Camera, Undistorter         # vendored newprep/tirpp (on sys.path via prep_v2._tirpp)
from .lbfgs_np import lbfgs

_SIDES = ("left", "right", "top", "bottom")
_SIDE_KC = {"left": (0, 0), "right": (1, 0), "top": (2, 1), "bottom": (3, 1)}


def _dirs_from_lp(lam, phi):
    c = np.cos(phi)
    return np.stack([c * np.sin(lam), np.sin(phi), c * np.cos(lam)], -1)


def _lp_from_dirs(d):
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    lam = np.arctan2(d[..., 0], d[..., 2])
    phi = np.arctan2(d[..., 1], np.hypot(d[..., 0], d[..., 2]))
    return lam, phi


def _stereo(d):
    """Stereographic projection (normalised units: focal length 1) with the optical axis at +z."""
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    return 2.0 * d[..., :2] / (1.0 + d[..., 2:3])


def _merge_collinear(seg, ang_tol=np.deg2rad(3.0), off_tol=2.5):
    """Greedy merge of LSD segments that lie on one straight line (same direction, same offset)."""
    groups = []
    for x0, y0, x1, y1 in seg:
        p0, p1 = np.array([x0, y0]), np.array([x1, y1])
        d = p1 - p0; d /= max(np.linalg.norm(d), 1e-9)
        for g in groups:
            if abs(abs(d @ g["d"]) - 1) < 1 - np.cos(ang_tol) and abs((p0 - g["p"]) @ g["n"]) < off_tol \
                    and abs((p1 - g["p"]) @ g["n"]) < off_tol:
                g["pts"] += [p0, p1]
                break
        else:
            groups.append({"p": p0, "d": d, "n": np.array([-d[1], d[0]]), "pts": [p0, p1]})
    out = []
    for g in groups:
        t = [(q - g["p"]) @ g["d"] for q in g["pts"]]
        a, b = g["p"] + min(t) * g["d"], g["p"] + max(t) * g["d"]
        out.append([a[0], a[1], b[0], b[1]])
    return np.array(out, np.float64).reshape(-1, 4)


# ------------------------------------------------------------------------------------------------ energies + grads
def _conformal_eg(P, w, cosphi, rows=None):
    """Eq. 2 (madcow.py _conformal) and its gradient w.r.t. P (nphi, nlam, 2). rows: bool mask on the quads."""
    u, v = P[..., 0], P[..., 1]
    du_l = u[:-1, 1:] - u[:-1, :-1]; dv_l = v[:-1, 1:] - v[:-1, :-1]
    du_p = u[1:, :-1] - u[:-1, :-1]; dv_p = v[1:, :-1] - v[:-1, :-1]
    c = cosphi[:-1, :-1]
    A = dv_l + c * du_p
    B = du_l - c * dv_p
    ww = w[:-1, :-1] ** 2
    t = ww * (A ** 2 + B ** 2)
    if rows is not None:
        e = t[rows].sum()
        ww = np.where(rows, ww, 0.0)
    else:
        e = t.sum()
    gA = ww * (2 * A); gB = ww * (2 * B)
    G = np.zeros_like(P)
    Gu, Gv = G[..., 0], G[..., 1]
    Gu[:-1, 1:] += gB; Gu[:-1, :-1] -= gB                      # du_l
    cgA, cgB = c * gA, c * gB
    Gu[1:, :-1] += cgA; Gu[:-1, :-1] -= cgA                    # du_p (through A)
    Gv[:-1, 1:] += gA; Gv[:-1, :-1] -= gA                      # dv_l
    Gv[1:, :-1] -= cgB; Gv[:-1, :-1] += cgB                    # dv_p (through B, sign -)
    return e, G


def _smooth_eg(P, w, cosphi):
    """madcow.py _smooth and its gradient (u and v in one array op; same values as per component)."""
    ww = (w[1:-1, :-1] * cosphi[1:-1, :-1]) ** 2
    d2 = P[2:, :-1] - 2 * P[1:-1, :-1] + P[:-2, :-1]                      # (.., 2): d2u, d2v
    m = P[2:, 1:] - P[2:, :-1] - P[1:-1, 1:] + P[1:-1, :-1]               # mu, mv
    d2s, ms = d2 ** 2, m ** 2
    e = (ww * (d2s[..., 0] + d2s[..., 1] + ms[..., 0] + ms[..., 1])).sum()
    w3 = ww[..., None]
    g2 = w3 * (2 * d2); gm = w3 * (2 * m)
    G = np.zeros_like(P)
    G[2:, :-1] += g2; G[1:-1, :-1] -= 2 * g2; G[:-2, :-1] += g2
    G[2:, 1:] += gm; G[2:, :-1] -= gm; G[1:-1, 1:] -= gm; G[1:-1, :-1] += gm
    return e, G


def _gather(flat, idx, wts):
    """q = sum_k w_k flat[idx_k] (madcow.py: (flat[idx] * w[..., None]).sum(-2))."""
    return (flat[idx] * wts[..., None]).sum(-2)


def _scatter(gq, idx, wts, n):
    """Adjoint of _gather: d/dflat of sum(gq * q)."""
    i = idx.ravel()
    gw0 = (gq[..., None, 0] * wts).ravel(); gw1 = (gq[..., None, 1] * wts).ravel()
    return np.stack([np.bincount(i, gw0, n), np.bincount(i, gw1, n)], 1)


_AUTO_NM = []


def _auto_numerics():
    if not _AUTO_NM:
        nm = None
        import platform
        if platform.machine().lower() in ("aarch64", "arm64"):
            try:
                from .torch_numerics import TorchNumerics
                nm = TorchNumerics()
            except OSError:                                  # no system OpenBLAS: fall back to NumPy rounding
                nm = None
        _AUTO_NM.append(nm)
    return _AUTO_NM[0]


class _GeomCache:
    """Frame-independent geometry of one camera (madcow.py __init__), shared by all warpers of that camera."""
    _store: dict = {}

    @classmethod
    def get(cls, cam: Camera, step_deg: float, margin_deg: float, exact: bool):
        key = (cam.fx, cam.fy, cam.cx, cam.cy, cam.k1, cam.k2, cam.p1, cam.p2, cam.k3, cam.width, cam.height,
               float(step_deg), float(margin_deg), bool(exact))       # exact / fast project vertices differently
        g = cls._store.get(key)
        if g is None:
            if len(cls._store) >= 8:                              # a few cameras at most; never grow without bound
                cls._store.pop(next(iter(cls._store)))
            g = cls._store[key] = cls._build(cam, step_deg, margin_deg)
        return g

    @staticmethod
    def _build(cam, step_deg, margin_deg):
        g = {}
        K, D = cam.K, cam.D
        w, h = cam.width, cam.height
        g["rect"] = Undistorter(cam, "full_fov")
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
        nrm = cv2.undistortPoints(np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2), K, D).reshape(h, w, 2)
        g["sensor_dirs"] = np.concatenate([nrm, np.ones((h, w, 1))], -1)
        lam, phi = _lp_from_dirs(g["sensor_dirs"])
        g["tan_max"] = float(np.hypot(nrm[..., 0], nrm[..., 1]).max()) * 1.02
        s, m = np.deg2rad(step_deg), np.deg2rad(margin_deg)
        g["lams"] = np.arange(lam.min() - m, lam.max() + m + s, s)
        g["phis"] = np.arange(phi.min() - m, phi.max() + m + s, s)
        g["step"] = s
        return g


class MaDCoWWarper:
    """Drop-in replacement for madcow.MaDCoWWarper without torch (see the module docstring).

    exact_fma: reproduce torch's fused multiply-add rounding inside L-BFGS (True) or use plain p + t * d (False,
    default). Measured: it does not bring the result closer to torch (other 1-ulp differences dominate, see
    lbfgs_np) and costs ~5x in the optimiser, so it is off."""

    def __init__(self, camera: Camera | None = None, mode: str = "rect", step_deg: float = 2.0,
                 margin_deg: float = 2.0, w_line: float = 25.0, w_conf: float = 1.0, w_smooth: float = 12.0,
                 w_dvc: float = 1.0, w_rect: float = 50.0, w_anchor: float = 1.0, c_blend: float = 30.0,
                 iters: int = 80, max_rois: int = 4, max_lines: int = 40, roi_min_radius: float = 0.40,
                 content_aware: bool = True, exact_fma: bool = False, numerics="auto"):
        self.camera = camera or Camera()
        self.mode = mode
        self.exact_fma = exact_fma
        # torch_numerics.TorchNumerics: bit-exact torch rounding; "auto": the Jetson's numerics on aarch64 (when the
        # system libopenblas.so.0 that torch links is present), else None (fast NumPy rounding, see tests)
        self.nm = _auto_numerics() if isinstance(numerics, str) and numerics == "auto" else numerics
        self.p = dict(w_line=w_line, w_conf=w_conf, w_smooth=w_smooth, w_dvc=w_dvc, w_rect=w_rect,
                      w_anchor=w_anchor, c_blend=c_blend, iters=iters, max_rois=max_rois, max_lines=max_lines,
                      roi_min_radius=roi_min_radius, content_aware=content_aware, step_deg=step_deg)
        cam = self.camera
        self.K, self.D = cam.K, cam.D
        self.f = 0.5 * (cam.fx + cam.fy)
        self.w, self.h = cam.width, cam.height
        g = _GeomCache.get(cam, step_deg, margin_deg, self.nm is not None)
        # Everything below depends only on the camera; the cached geometry is reused, the rest is cheap.
        self.rect = g["rect"]
        self.sensor_dirs = g["sensor_dirs"]
        self.tan_max = g["tan_max"]
        self.lams, self.phis, self.step = g["lams"], g["phis"], g["step"]
        if "V_dir" not in g:
            L, P = np.meshgrid(self.lams, self.phis)
            g["V_lam"], g["V_phi"] = L, P
            g["V_dir"] = _dirs_from_lp(L, P)
            g["V_sg"] = _stereo(g["V_dir"])
            sx, sy = self._dir_to_sensor(g["V_dir"])
            inside = (sx >= -1) & (sx <= self.w) & (sy >= -1) & (sy <= self.h)
            g["V_in"] = cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            n = 48
            bx = np.linspace(0, self.w - 1, n); by = np.linspace(0, self.h - 1, n)
            g["border"] = {"left": np.stack([np.zeros(n), by], 1), "right": np.stack([np.full(n, self.w - 1.0), by], 1),
                           "top": np.stack([bx, np.zeros(n)], 1), "bottom": np.stack([bx, np.full(n, self.h - 1.0)], 1)}
            g["border_lp"] = {k: _lp_from_dirs(self._sensor_xy_to_dir(v)) for k, v in g["border"].items()}
            theta = np.arccos(np.clip(g["V_dir"][..., 2], -1, 1))
            g["anchor"] = theta < np.deg2rad(12)
            for v in list(g.values()):                          # shared between warpers: make accidental writes fail
                for a in (v.values() if isinstance(v, dict) else [v]):
                    for arr in (a if isinstance(a, tuple) else [a]):
                        if isinstance(arr, np.ndarray):
                            arr.setflags(write=False)
        self.V_lam, self.V_phi, self.V_dir, self.V_sg = g["V_lam"], g["V_phi"], g["V_dir"], g["V_sg"]
        self.nphi, self.nlam = self.V_lam.shape
        self.V_in, self.border, self.border_lp, self.anchor = g["V_in"], g["border"], g["border_lp"], g["anchor"]
        self.mask = None
        self.log = {}
        self._P = None

    # ------------------------------------------------------------------ geometry helpers (verbatim)
    def _sensor_xy_to_dir(self, xy):
        nrm = cv2.undistortPoints(xy.reshape(-1, 1, 2).astype(np.float64), self.K, self.D).reshape(-1, 2)
        return np.concatenate([nrm, np.ones((len(nrm), 1))], 1)

    def _dir_to_sensor(self, d):
        shp = d.shape[:-1]
        d = d.reshape(-1, 3)
        z = d[:, 2]
        ok = z > 1e-6
        x = np.where(ok, d[:, 0] / np.where(ok, z, 1), 1e6); y = np.where(ok, d[:, 1] / np.where(ok, z, 1), 1e6)
        ok &= np.hypot(x, y) <= self.tan_max
        if self.nm is not None:
            # exact mode: the very call madcow.py makes. The aarch64 OpenCV build contracts projectPoints' arithmetic
            # into FMAs (measured under qemu cortex-a78ae: float64 equal on ~63 % of points), so _project is not
            # bit-identical there
            pts = np.stack([np.where(ok, x, 0), np.where(ok, y, 0), np.ones_like(x)], 1)
            img, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), self.K, self.D)
            px, py = img[:, 0, 0], img[:, 0, 1]
        else:
            px, py = self._project(np.where(ok, x, 0), np.where(ok, y, 0))
        sx = np.where(ok, px, -1e6).reshape(shp); sy = np.where(ok, py, -1e6).reshape(shp)
        return sx, sy

    def _project(self, x, y):
        """cv2.projectPoints((x, y, 1), rvec=0, tvec=0, K, D) in NumPy, ~6x faster on 10^5 points.

        Same formula and operation order as OpenCV 4.10 cvProjectPoints2Internal (calib3d/src/calibration.cpp) with
        R = I, t = 0, Z = 1, k4..k6 = s1..s4 = tau = 0, all of whose extra terms are exact no-ops (+0, *1).
        On x86 OpenCV does not contract these into FMAs, so this is bit-identical there; on aarch64 it does (float64
        differs on ~37 % of points, float32 maps were equal on 300k samples), so the exact mode calls cv2 instead."""
        k1, k2, p1, p2, k3 = self.D
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        a1 = 2 * x * y
        a2 = r2 + 2 * x * x
        a3 = r2 + 2 * y * y
        cdist = 1 + k1 * r2 + k2 * r4 + k3 * r6
        xd = x * cdist + p1 * a1 + p2 * a2
        yd = y * cdist + p1 * a3 + p2 * a1
        return xd * fx + cx, yd * fy + cy

    def _bilinear(self, lam, phi):
        fc = (np.asarray(lam) - self.lams[0]) / self.step
        fr = (np.asarray(phi) - self.phis[0]) / self.step
        c0 = np.clip(np.floor(fc).astype(int), 0, self.nlam - 2); r0 = np.clip(np.floor(fr).astype(int), 0, self.nphi - 2)
        a = np.clip(fc - c0, 0, 1); b = np.clip(fr - r0, 0, 1)
        idx = np.stack([r0 * self.nlam + c0, r0 * self.nlam + c0 + 1, (r0 + 1) * self.nlam + c0, (r0 + 1) * self.nlam + c0 + 1], -1)
        wts = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], -1)
        return idx, wts

    def forward_px(self, lam, phi, P=None):
        P = self._P if P is None else P
        idx, wts = self._bilinear(lam, phi)
        flat = P.reshape(-1, 2)
        q = (flat[idx] * wts[..., None]).sum(-2)
        return q * self.f - self._origin

    def forward_sensor(self, xy):
        lam, phi = _lp_from_dirs(self._sensor_xy_to_dir(xy))
        return self.forward_px(lam, phi)

    # ------------------------------------------------------------------ content (verbatim from madcow.py)
    def _content(self, img):
        R = self.rect.undistort(np.asarray(img, np.float32))
        M = self.rect.mask
        lo, hi = np.percentile(R[M], [1, 99])
        r8 = (np.clip((R - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
        r8[~M] = 0
        nk = self.rect.new_K
        Me = cv2.erode(M.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        lines = []
        if self.p["content_aware"]:
            seg = cv2.createLineSegmentDetector().detect(cv2.GaussianBlur(r8, (0, 0), 1.0))[0]
            if seg is not None:
                seg = seg.reshape(-1, 4)
                ln = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
                keep = ln >= 0.08 * min(self.w, self.h)
                seg, ln = seg[keep], ln[keep]
                ok = [Me[int(round(y0)), int(round(x0))] and Me[int(round(y1)), int(round(x1))] for x0, y0, x1, y1 in seg]
                seg, ln = seg[np.array(ok, bool)] if len(seg) else seg, ln[np.array(ok, bool)] if len(seg) else ln
                seg = _merge_collinear(seg[np.argsort(-ln)])
                ln = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
                for x0, y0, x1, y1 in seg[np.argsort(-ln)][: self.p["max_lines"]]:
                    a = np.array([(x0 - nk[0, 2]) / nk[0, 0], (y0 - nk[1, 2]) / nk[1, 1], 1.0])
                    b = np.array([(x1 - nk[0, 2]) / nk[0, 0], (y1 - nk[1, 2]) / nk[1, 1], 1.0])
                    lines.append((a / np.linalg.norm(a), b / np.linalg.norm(b), (x0, y0, x1, y1)))
        rois = []
        Rf = r8.astype(np.float32)
        Mf = M.astype(np.float32)

        def nblur(x, s):
            return cv2.GaussianBlur(x * Mf, (0, 0), s) / np.maximum(cv2.GaussianBlur(Mf, (0, 0), s), 1e-3)
        sal = nblur(np.abs(Rf - nblur(Rf, 6)) * Mf, 3)
        sal[~Me] = 0
        if self.p["content_aware"] and self.p["max_rois"] > 0:
            thr = np.percentile(sal[Me], 92)
            bw = ((sal > thr) & Me).astype(np.uint8)
            bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, lab, stats, cents = cv2.connectedComponentsWithStats(bw)
            area_tot = Me.sum()
            ys, xs = np.nonzero(M)
            rmax = np.hypot(xs - nk[0, 2], ys - nk[1, 2]).max()
            cand = []
            for k in range(1, n):
                a = stats[k, cv2.CC_STAT_AREA]
                if not (0.002 * area_tot <= a <= 0.06 * area_tot):
                    continue
                cx, cy = cents[k]
                if np.hypot(cx - nk[0, 2], cy - nk[1, 2]) / rmax < self.p["roi_min_radius"]:
                    continue
                cand.append((a * sal[lab == k].mean(), k))
            for _, k in sorted(cand, reverse=True)[: self.p["max_rois"]]:
                rois.append(cv2.dilate((lab == k).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        Rfill = np.where(M, Rf, nblur(Rf, 6))
        g = nblur(np.hypot(cv2.Sobel(Rfill, cv2.CV_32F, 1, 0), cv2.Sobel(Rfill, cv2.CV_32F, 0, 1)), 4)
        vx, vy, vok = self._vertex_rect_px()
        gv = np.zeros(vx.shape, np.float32)
        gi = np.clip(np.round(vx).astype(int), 0, R.shape[1] - 1); gj = np.clip(np.round(vy).astype(int), 0, R.shape[0] - 1)
        gv[vok] = g[gj[vok], gi[vok]]
        p95 = np.percentile(g[M], 95) + 1e-6
        wv = np.where(self.V_in, 0.5 + 1.5 * np.clip(gv / p95, 0, 1), 0.2).astype(np.float32)
        roi_v = []
        for rm in rois:
            inr = np.zeros(vx.shape, bool)
            inr[vok] = rm[gj[vok], gi[vok]]
            if inr.sum() >= 4:
                roi_v.append(inr)
        return lines, roi_v, wv, r8, rois

    def _vertex_rect_px(self):
        d = self.V_dir
        ok = d[..., 2] > 1e-3
        x = d[..., 0] / np.where(ok, d[..., 2], 1); y = d[..., 1] / np.where(ok, d[..., 2], 1)
        nk = self.rect.new_K
        px = x * nk[0, 0] + nk[0, 2]; py = y * nk[1, 1] + nk[1, 2]
        H, W = self.rect.mask.shape
        ok &= (px >= 0) & (px <= W - 1) & (py >= 0) & (py <= H - 1)
        return px, py, ok

    # ------------------------------------------------------------------ Section 4.1: one ROI's linear perspective
    def _roi_projection(self, inr, w, cosphi, sg):
        if self.nm is not None:
            fg, prm0, T_of = self._roi_problem_exact(inr, w, cosphi, sg, self.nm)
            prm, _ = lbfgs(fg, prm0, lr=1, max_iter=60, nm=self.nm)
            return T_of(prm, self.V_dir)
        fg, prm0, T_of = self._roi_problem(inr, w, cosphi, sg)
        prm, _ = lbfgs(fg, prm0, lr=1, max_iter=60, exact_fma=self.exact_fma)
        return T_of(prm, self.V_dir)

    def _roi_problem(self, inr, w, cosphi, sg):
        """(energy+gradient of the 6 parameters lam, phi, a, b, tx, ty; their start; T_of(prm, dirs))."""
        dirs = self.V_dir[inr]
        cen = dirs.mean(0); cen /= np.linalg.norm(cen)
        mid = cen + np.array([0, 0, 1.0]); mid /= np.linalg.norm(mid)
        lam0, phi0 = _lp_from_dirs(mid)
        theta = np.arccos(np.clip(mid[2], -1, 1))
        t0 = _stereo(mid[None])[0]
        prm0 = np.array([lam0, phi0, 1.0 / np.cos(theta / 2) ** 2, 0.0, t0[0], t0[1]], np.float64)
        Vin = self.V_dir[inr]                                                    # only the ROI's vertices reach the energy
        a0 = inr[:-1, :-1].astype(int) + inr[:-1, 1:].astype(int) + inr[1:, :-1].astype(int)
        bq = (a0 > 0) & (a0 < 3)
        # Only the boundary quads bq enter the energy. Evaluate it on their bounding box (+1 vertex row / column):
        # the selected quads, their values and their row-major order are unchanged, so the sum is bit-identical,
        # and every ROI vertex outside the box has an exactly zero gradient, as on the full grid.
        qr, qc = np.nonzero(bq)
        box = (slice(qr.min(), qr.max() + 2), slice(qc.min(), qc.max() + 2))
        bq_b = bq[qr.min():qr.max() + 1, qc.min():qc.max() + 1]
        w_b, cos_b, sg_b = w[box], cosphi[box], sg[box]
        inr_b = inr[box]
        rr, cc = np.nonzero(inr)                                         # ROI vertices, row-major (= T's order)
        sel = (rr >= box[0].start) & (rr < box[0].stop) & (cc >= box[1].start) & (cc < box[1].stop)

        def frames(lam, phi):
            sl, cl, sp, cp = np.sin(lam), np.cos(lam), np.sin(phi), np.cos(phi)
            z = np.array([cp * sl, sp, cp * cl])
            x = np.array([cl, 0.0, -sl])
            y = np.array([z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]])  # cross(z, x)
            return z, x, y, (sl, cl, sp, cp)

        def T_of(prm, V):
            lam, phi, a, b, tx, ty = prm
            z, x, y, _ = frames(lam, phi)
            pz = np.maximum((V * z).sum(-1), 1e-3)
            px = (V * x).sum(-1) / pz; py = (V * y).sum(-1) / pz
            return np.stack([a * px + b * py + tx, -b * px + a * py + ty], -1)

        def fg(prm):
            lam, phi, a, b, tx, ty = prm
            z, x, y, (sl, cl, sp, cp) = frames(lam, phi)
            Vz = (Vin * z).sum(-1)
            pz = np.maximum(Vz, 1e-3)
            free = Vz > 1e-3                                             # clamp_min passes the gradient only above 1e-3
            px = (Vin * x).sum(-1) / pz; py = (Vin * y).sum(-1) / pz
            T = np.stack([a * px + b * py + tx, -b * px + a * py + ty], -1)
            P = sg_b.copy(); P[inr_b] = T[sel]
            e, G = _conformal_eg(P, w_b, cos_b, rows=bq_b)
            gT = np.zeros_like(T); gT[sel] = G[inr_b]                   # (n, 2)
            gpx = a * gT[:, 0] - b * gT[:, 1]; gpy = b * gT[:, 0] + a * gT[:, 1]
            # d frame / d lam, d phi (z, x, y as functions of lam, phi; y = cross(z, x))
            dz_l = np.array([cp * cl, 0.0, -cp * sl]); dz_p = np.array([-sp * sl, cp, -sp * cl])
            dx_l = np.array([-sl, 0.0, -cl])
            dy_l = np.array([-sp * cl, 0.0, sp * sl]); dy_p = np.array([-cp * sl, -sp, -cp * cl])
            fz = np.where(free, 1.0, 0.0)

            def dproj(dx, dy, dz):
                vz = (Vin @ dz) * fz
                return ((Vin @ dx) - px * vz) / pz, ((Vin @ dy) - py * vz) / pz
            dpx_l, dpy_l = dproj(dx_l, dy_l, dz_l)
            dpx_p, dpy_p = dproj(np.zeros(3), dy_p, dz_p)
            grad = np.array([(gpx * dpx_l + gpy * dpy_l).sum(), (gpx * dpx_p + gpy * dpy_p).sum(),
                             (gT[:, 0] * px + gT[:, 1] * py).sum(), (gT[:, 0] * py - gT[:, 1] * px).sum(),
                             gT[:, 0].sum(), gT[:, 1].sum()])
            return e, grad

        return fg, prm0, T_of

    def _roi_problem_exact_dense(self, inr, w, cosphi, sg, nm):
        """_roi_problem with torch's rounding: madcow.py _roi_projection's T_of + where + masked conformal energy,
        forward op by op, backward with torch's formulas in the engine's accumulation order (simulated):
          lam  <- sin#10 (x), cos#9 (x), cos#6 (z), sin#2 (z);  phi <- cos#5, sin#4, cos#1
          a    <- a*py, a*px;  b <- -(b) (in -b*px), b*py;  px <- (-b)*px, a*px;  py <- a*py, b*py
          pz   <- py, px;  x <- (Vd*x), cross;  z <- (Vd*z), cross;  P <- v, u
        Sums over the grid (sum_to of the scalars a, b, tx, ty and of the 3-vectors) run over the full mesh with
        zeros outside the ROI, as torch does, so the cascade groups the same terms."""
        from .torch_numerics import tsum, tsum_inner, tsum_outer, tsum_strided
        V = nm.lanes
        dirs = self.V_dir[inr]
        cen = dirs.mean(0); cen /= np.linalg.norm(cen)
        mid = cen + np.array([0, 0, 1.0]); mid /= np.linalg.norm(mid)
        lam0, phi0 = _lp_from_dirs(mid)
        theta = np.arccos(np.clip(mid[2], -1, 1))
        t0 = _stereo(mid[None])[0]
        prm0 = np.array([lam0, phi0, 1.0 / np.cos(theta / 2) ** 2, 0.0, t0[0], t0[1]], np.float64)
        a0 = inr[:-1, :-1].astype(int) + inr[:-1, 1:].astype(int) + inr[1:, :-1].astype(int)
        bq = (a0 > 0) & (a0 < 3)
        Vd = self.V_dir
        c = cosphi[:-1, :-1]
        ww = w[:-1, :-1] ** 2
        gE = np.where(bq, 1.0 * ww, 0.0)                     # d(sum of (ww*e)[bq]) / d e
        inr2 = inr[..., None]
        cos, sin = nm.cos, nm.sin

        def frames(lam, phi):
            c1 = cos(phi); s2 = sin(lam); s4 = sin(phi); c5 = cos(phi); c6 = cos(lam); c9 = cos(lam); s10 = sin(lam)
            z = np.array([c1 * s2, s4, c5 * c6])
            x = np.array([c9, 0.0, -s10])
            return z, x, nm.cross(z, x), (c1, s2, c5, c6)

        def project(prm, D):
            lam, phi, a, b, tx, ty = (float(v) for v in prm)
            z, x, y, cs = frames(lam, phi)
            sz = tsum_inner(D * z, V); pz = np.maximum(sz, 1e-3)
            sx = tsum_inner(D * x, V); px = sx / pz
            sy = tsum_inner(D * y, V); py = sy / pz
            T = np.stack([(a * px + b * py) + tx, ((-b) * px + a * py) + ty], -1)
            return T, (z, x, y, cs, sz, pz, sx, px, sy, py)

        def T_of(prm, D):
            return project(prm, D)[0]

        def fg(prm):
            lam, phi, a, b, tx, ty = (float(v) for v in prm)
            T, (z, x, y, (c1, s2, c5, c6), sz, pz, sx, px, sy, py) = project(prm, Vd)
            P = np.where(inr2, T, sg)
            u, v = P[..., 0], P[..., 1]
            du_l = u[:-1, 1:] - u[:-1, :-1]; dv_l = v[:-1, 1:] - v[:-1, :-1]
            du_p = u[1:, :-1] - u[:-1, :-1]; dv_p = v[1:, :-1] - v[:-1, :-1]
            A = dv_l + c * du_p
            B = du_l - c * dv_p
            E = tsum((ww * (A * A + B * B))[bq], V)
            # backward
            gA = gE * (2 * A); gB = gE * (2 * B)
            gdup = gA * c; gdvp = (-gB) * c
            Gu = np.zeros(u.shape); Gv = np.zeros(u.shape)
            Gu[:-1, :-1] += -gdup; Gu[1:, :-1] += gdup; Gu[:-1, :-1] += -gB; Gu[:-1, 1:] += gB
            Gv[:-1, :-1] += -gdvp; Gv[1:, :-1] += gdvp; Gv[:-1, :-1] += -gA; Gv[:-1, 1:] += gA
            gT0 = np.where(inr, Gu, 0.0); gT1 = np.where(inr, Gv, 0.0)
            g_ty = tsum_strided(gT1); g_tx = tsum_strided(gT0)            # sums of grad[..., k] views (stride 2)
            g_a29 = tsum(gT1 * py, V); g_py = gT1 * a
            g_nb = tsum(gT1 * px, V); g_px = gT1 * (-b)
            g_b24 = tsum(gT0 * py, V); g_py = g_py + gT0 * b
            g_a23 = tsum(gT0 * px, V); g_px = g_px + gT0 * a
            g_sy = g_py / pz; g_pz = -g_py * ((sy / pz) / pz)
            g_sx = g_px / pz; g_pz = g_pz + -g_px * ((sx / pz) / pz)
            g_sz = np.where(sz >= 1e-3, g_pz, 0.0)
            g_z = tsum_outer((g_sz[..., None] * Vd).reshape(-1, 3), V)
            g_x = tsum_outer((g_sx[..., None] * Vd).reshape(-1, 3), V)
            g_y = tsum_outer((g_sy[..., None] * Vd).reshape(-1, 3), V)
            g_x = g_x + nm.cross(g_y, z)
            g_z = g_z + nm.cross(x, g_y)

            def sinb(g, t):                                    # SinBackward: grad * cos(self)
                return g * cos(t)

            def cosb(g, t):                                    # CosBackward: grad * -sin(self)
                return g * -sin(t)
            g_lam = ((sinb(-g_x[2], lam) + cosb(g_x[0], lam)) + cosb(g_z[2] * c5, lam)) + sinb(g_z[0] * c1, lam)
            g_phi = (cosb(g_z[2] * c6, phi) + sinb(g_z[1], phi)) + cosb(g_z[0] * s2, phi)
            grad = np.array([g_lam, g_phi, g_a29 + g_a23, (-g_nb) + g_b24, g_tx, g_ty])
            return E, grad

        return fg, prm0, T_of

    def _roi_problem_exact(self, inr, w, cosphi, sg, nm):
        """_roi_problem_exact_dense, computed on the ROI's vertices only (same bits).

        The ROI energy's gradient is exactly zero outside the ROI vertices S (where-backward), and the conformal
        energy only reaches the bounding box of its boundary quads. The full-mesh sums of the dense version are
        replaced by SumPlans: torch's cascade over the mesh, compiled to the additions it performs on S (adding an
        exact 0.0 never changes a value), so every sum is bit-identical at O(|S|) cost."""
        from .torch_numerics import SumPlan, tsum, tsum_inner
        V = nm.lanes
        dirs = self.V_dir[inr]
        cen = dirs.mean(0); cen /= np.linalg.norm(cen)
        mid = cen + np.array([0, 0, 1.0]); mid /= np.linalg.norm(mid)
        lam0, phi0 = _lp_from_dirs(mid)
        theta = np.arccos(np.clip(mid[2], -1, 1))
        t0 = _stereo(mid[None])[0]
        prm0 = np.array([lam0, phi0, 1.0 / np.cos(theta / 2) ** 2, 0.0, t0[0], t0[1]], np.float64)
        a0 = inr[:-1, :-1].astype(int) + inr[:-1, 1:].astype(int) + inr[1:, :-1].astype(int)
        bq = (a0 > 0) & (a0 < 3)
        R, C = inr.shape
        rr, cc = np.nonzero(inr)                                        # S, row-major
        plan_c = SumPlan(R * C, rr * C + cc, "contiguous", V)          # torch.sum of a contiguous (R, C) tensor
        plan_r = SumPlan(R * C, rr * C + cc, "rowsum", V)              # strided views / per-column outer sums
        qr, qc = np.nonzero(bq)
        r0, r1, c0, c1 = qr.min(), qr.max() + 2, qc.min(), qc.max() + 2
        box = (slice(r0, r1), slice(c0, c1))
        bq_b = bq[r0:r1 - 1, c0:c1 - 1]
        sel = (rr >= r0) & (rr < r1) & (cc >= c0) & (cc < c1)          # S vertices inside the box
        inr_b = inr[box]
        c = cosphi[box][:-1, :-1]
        ww = w[box][:-1, :-1] ** 2
        gE = np.where(bq_b, 1.0 * ww, 0.0)
        sg_b = sg[box]
        VdS = self.V_dir[inr]
        cos, sin = nm.cos, nm.sin

        def frames(lam, phi):
            c1_ = cos(phi); s2 = sin(lam); s4 = sin(phi); c5 = cos(phi); c6 = cos(lam); c9 = cos(lam); s10 = sin(lam)
            z = np.array([c1_ * s2, s4, c5 * c6])
            x = np.array([c9, 0.0, -s10])
            return z, x, nm.cross(z, x), (c1_, s2, c5, c6)

        def project(prm, D):
            lam, phi, a, b, tx, ty = (float(v) for v in prm)
            z, x, y, cs = frames(lam, phi)
            sz = tsum_inner(D * z, V); pz = np.maximum(sz, 1e-3)
            sx = tsum_inner(D * x, V); px = sx / pz
            sy = tsum_inner(D * y, V); py = sy / pz
            T = np.stack([(a * px + b * py) + tx, ((-b) * px + a * py) + ty], -1)
            return T, (z, x, y, cs, sz, pz, sx, px, sy, py)

        def T_of(prm, D):
            return project(prm, D)[0]

        def fg(prm):
            lam, phi, a, b, tx, ty = (float(v) for v in prm)
            T, (z, x, y, (c1_, s2, c5, c6), sz, pz, sx, px, sy, py) = project(prm, VdS)
            P = sg_b.copy(); P[inr_b] = T[sel]
            u, v = P[..., 0], P[..., 1]
            du_l = u[:-1, 1:] - u[:-1, :-1]; dv_l = v[:-1, 1:] - v[:-1, :-1]
            du_p = u[1:, :-1] - u[:-1, :-1]; dv_p = v[1:, :-1] - v[:-1, :-1]
            A = dv_l + c * du_p
            B = du_l - c * dv_p
            E = tsum((ww * (A * A + B * B))[bq_b], V)
            gA = gE * (2 * A); gB = gE * (2 * B)
            gdup = gA * c; gdvp = (-gB) * c
            Gu = np.zeros(u.shape); Gv = np.zeros(u.shape)
            Gu[:-1, :-1] += -gdup; Gu[1:, :-1] += gdup; Gu[:-1, :-1] += -gB; Gu[:-1, 1:] += gB
            Gv[:-1, :-1] += -gdvp; Gv[1:, :-1] += gdvp; Gv[:-1, :-1] += -gA; Gv[:-1, 1:] += gA
            gT0 = np.zeros(len(rr)); gT1 = np.zeros(len(rr))
            gT0[sel] = Gu[inr_b]; gT1[sel] = Gv[inr_b]
            g_ty = plan_r(gT1.tolist()); g_tx = plan_r(gT0.tolist())
            g_a29 = plan_c((gT1 * py).tolist()); g_py = gT1 * a
            g_nb = plan_c((gT1 * px).tolist()); g_px = gT1 * (-b)
            g_b24 = plan_c((gT0 * py).tolist()); g_py = g_py + gT0 * b
            g_a23 = plan_c((gT0 * px).tolist()); g_px = g_px + gT0 * a
            g_sy = g_py / pz; g_pz = -g_py * ((sy / pz) / pz)
            g_sx = g_px / pz; g_pz = g_pz + -g_px * ((sx / pz) / pz)
            g_sz = np.where(sz >= 1e-3, g_pz, 0.0)
            Gz, Gx, Gy = g_sz[:, None] * VdS, g_sx[:, None] * VdS, g_sy[:, None] * VdS
            g_z = np.array([plan_r(Gz[:, k].tolist()) for k in range(3)])
            g_x = np.array([plan_r(Gx[:, k].tolist()) for k in range(3)])
            g_y = np.array([plan_r(Gy[:, k].tolist()) for k in range(3)])
            g_x = g_x + nm.cross(g_y, z)
            g_z = g_z + nm.cross(x, g_y)

            def sinb(g, t):
                return g * cos(t)

            def cosb(g, t):
                return g * -sin(t)
            g_lam = ((sinb(-g_x[2], lam) + cosb(g_x[0], lam)) + cosb(g_z[2] * c5, lam)) + sinb(g_z[0] * c1_, lam)
            g_phi = (cosb(g_z[2] * c6, phi) + sinb(g_z[1], phi)) + cosb(g_z[0] * s2, phi)
            return E, np.array([g_lam, g_phi, g_a29 + g_a23, (-g_nb) + g_b24, g_tx, g_ty])

        return fg, prm0, T_of

    # ------------------------------------------------------------------ per-frame solve
    def prepare(self, img: np.ndarray) -> "MaDCoWWarper":
        t0 = time.perf_counter()
        lines, roi_v, wv, r8, rois = self._content(img)
        t1 = time.perf_counter()
        sg = self.V_sg
        w = wv.astype(np.float64)
        cosphi = np.cos(self.V_phi)
        Ts = [self._roi_projection(inr, w, cosphi, sg) for inr in roi_v]
        t2 = time.perf_counter()
        if self.nm is not None:
            fg, x0, nP = self._main_problem_exact(lines, roi_v, Ts, w, cosphi, self.nm)
        else:
            fg, x0, nP = self._main_problem(lines, roi_v, Ts, w, cosphi)
        e0 = float(fg(x0)[0])
        x, nev = lbfgs(fg, x0, lr=1, max_iter=self.p["iters"], exact_fma=self.exact_fma, nm=self.nm)
        e1 = float(fg(x)[0])
        t3 = time.perf_counter()
        self._P = x[:nP].reshape(self.V_sg.shape).copy()
        self._sides = x[nP:].copy() if self.mode == "rect" else None
        self._build_maps()
        t4 = time.perf_counter()
        self.lines, self.roi_vertices, self.rois_rect = lines, roi_v, rois
        self.log = {"madcow_content_ms": 1000 * (t1 - t0), "madcow_roi_ms": 1000 * (t2 - t1),
                    "madcow_opt_ms": 1000 * (t3 - t2), "madcow_render_ms": 1000 * (t4 - t3),
                    "madcow_n_lines": len(lines), "madcow_n_rois": len(roi_v), "madcow_E0": e0, "madcow_E1": e1,
                    "madcow_evals": nev}
        return self

    def _main_problem(self, lines, roi_v, Ts, w, cosphi):
        """Eq. 6 (+ anchor, + rectangle sides): (energy+gradient of x = [P.ravel(), sides], x0, P.size)."""
        sg = self.V_sg
        init = sg.copy()
        if Ts:
            k = len(Ts)
            acc = np.zeros_like(sg); asum = np.zeros(sg.shape[:2])
            for T, inr in zip(Ts, roi_v):
                pts = sg[inr]
                d = ((sg[..., None, :] - pts[None, None]) ** 2).sum(-1).min(-1)
                al = np.exp(-self.p["c_blend"] * d)
                acc += al[..., None] * T; asum += al
            init = acc / k + (1 - asum / k)[..., None] * sg
            for T, inr in zip(Ts, roi_v):
                init[inr] = T[inr]
        L_idx, L_w = [], []
        for a, b, _ in lines:
            om = np.arccos(np.clip(a @ b, -1, 1))
            ts = np.linspace(0, 1, 12)
            pts = np.stack([(np.sin((1 - t) * om) * a + np.sin(t * om) * b) / max(np.sin(om), 1e-9) for t in ts])
            lam, phi = _lp_from_dirs(pts)
            i, w_ = self._bilinear(lam, phi)
            L_idx.append(i); L_w.append(w_)
        L_idx = np.stack(L_idx) if L_idx else None                   # (nL, 12, 4)
        L_w = np.stack(L_w) if L_w else None
        rect = self.mode == "rect"
        R_t = {s: self._bilinear(*self.border_lp[s]) for s in self.border_lp} if rect else {}
        x0 = init.ravel()
        if rect:
            ext = {s: _stereo(self._sensor_xy_to_dir(self.border[s])) for s in self.border}
            sides0 = np.array([ext["left"][:, 0].mean(), ext["right"][:, 0].mean(), ext["top"][:, 1].mean(),
                               ext["bottom"][:, 1].mean()], np.float64)
            x0 = np.concatenate([x0, sides0])
        anc = self.anchor; sg_anc = sg[anc]
        rois_T = [(inr, T[inr]) for T, inr in zip(Ts, roi_v)]
        pr = self.p
        shp, nP = sg.shape, sg.size
        nV = nP // 2
        scale = 1.0 / self.step ** 2

        def fg(x):
            P = x[:nP].reshape(shp)
            flat = P.reshape(-1, 2)
            ec, Gc = _conformal_eg(P, w, cosphi)
            es, Gs = _smooth_eg(P, w, cosphi)
            e = pr["w_conf"] * ec + pr["w_smooth"] * es
            G = pr["w_conf"] * Gc + pr["w_smooth"] * Gs
            for inr, T in rois_T:
                r = P[inr] - T
                e = e + pr["w_dvc"] * (r ** 2).sum()
                G[inr] += pr["w_dvc"] * (2 * r)
            if L_idx is not None:                                      # Eqs. 4-5, all lines at once
                q = _gather(flat, L_idx, L_w)                          # (nL, 12, 2)
                dvec = q[:, -1] - q[:, 0]
                nrm = np.linalg.norm(dvec, axis=-1, keepdims=True)
                m = np.maximum(nrm, 1e-9)
                uu = dvec / m
                n = np.stack([-uu[:, 1], uu[:, 0]], -1)                # (u @ R90.T), R90 = [[0, -1], [1, 0]]
                aq = q - q[:, :1]
                r = (aq * n[:, None]).sum(-1)                           # (nL, 12)
                e = e + pr["w_line"] * (r ** 2).sum()
                gr = pr["w_line"] * (2 * r)
                gq = gr[..., None] * n[:, None]                         # through q_j - q_0
                gq[:, 0] -= gq.sum(1)
                gn = (gr[..., None] * aq).sum(1)                        # d/dn
                gu = np.stack([gn[:, 1], -gn[:, 0]], -1)               # R90^T gn
                proj = np.where(nrm > 1e-9, (gu * uu).sum(-1, keepdims=True), 0.0)
                gd = (gu - proj * uu) / m                               # d(dvec / max(|dvec|, 1e-9))
                gq[:, -1] += gd; gq[:, 0] -= gd
                G += _scatter(gq, L_idx, L_w, nV).reshape(shp)
            ra = P[anc] - sg_anc
            e = e + pr["w_anchor"] * (ra ** 2).sum()
            G[anc] += pr["w_anchor"] * (2 * ra)
            if rect:
                sides = x[nP:]
                gs = np.zeros(4)
                for side, (i, w_) in R_t.items():
                    q = _gather(flat, i, w_)
                    k, c = _SIDE_KC[side]
                    rr = q[:, c] - sides[k]
                    e = e + pr["w_rect"] * (rr ** 2).sum()
                    g = pr["w_rect"] * (2 * rr)
                    gqs = np.zeros_like(q); gqs[:, c] = g
                    G += _scatter(gqs, i, w_, nV).reshape(shp)
                    gs[k] -= g.sum()
                return e * scale, np.concatenate([G.ravel() * scale, gs * scale])
            return e * scale, G.ravel() * scale

        return fg, x0, nP

    def _main_problem_exact(self, lines, roi_v, Ts, w, cosphi, nm):
        """Same energy as _main_problem, evaluated with torch's own rounding (forward and autograd).

        Forward: madcow.py prepare()'s energy() operation by operation; every .sum() is torch's cascade sum (nm.lanes).
        Backward: each node's torch 2.8 derivative formula (tools/autograd/derivatives.yaml, FunctionsManual.cpp), and
        every gradient buffer summed in the order torch's engine fills it (ready queue = max-heap on sequence_nr;
        derived by simulating engine.cpp on this graph):
          P.grad = anchor, dvc (last ROI first), smooth v, smooth u, conformal v, conformal u, flat
          flat   = rect bottom, top, right, left, lines
          conformal u = u[:-1,:-1] (from du_p), u[1:,:-1], u[:-1,:-1] (from du_l), u[:-1,1:]   (v: same with dv)
          smooth u    = mu: u[1:-1,:-1], u[1:-1,1:], u[2:,:-1], u[2:,1:]; d2u: u[:-2,:-1], u[1:-1,:-1], u[2:,:-1]
          lines q     = q - q0 (direct), q0 (sum_to over the 12 points), q[:, 0], q[:, -1]
        """
        from .torch_numerics import tsum, tsum_outer
        V = nm.lanes
        sg = self.V_sg
        init = sg.copy()
        if Ts:
            k = len(Ts)
            acc = np.zeros_like(sg); asum = np.zeros(sg.shape[:2])
            for T, inr in zip(Ts, roi_v):
                pts = sg[inr]
                d = ((sg[..., None, :] - pts[None, None]) ** 2).sum(-1).min(-1)
                al = np.exp(-self.p["c_blend"] * d)
                acc += al[..., None] * T; asum += al
            init = acc / k + (1 - asum / k)[..., None] * sg
            for T, inr in zip(Ts, roi_v):
                init[inr] = T[inr]
        L_idx, L_w = [], []
        for a, b, _ in lines:
            om = np.arccos(np.clip(a @ b, -1, 1))
            ts_ = np.linspace(0, 1, 12)
            pts = np.stack([(np.sin((1 - t) * om) * a + np.sin(t * om) * b) / max(np.sin(om), 1e-9) for t in ts_])
            i, w_ = self._bilinear(*_lp_from_dirs(pts))
            L_idx.append(i); L_w.append(w_)
        L_idx = np.stack(L_idx) if L_idx else None
        L_w = np.stack(L_w) if L_w else None
        rect = self.mode == "rect"
        R_t = [(s_, *self._bilinear(*self.border_lp[s_])) for s_ in self.border_lp] if rect else []
        x0 = init.ravel()
        if rect:
            ext = {s_: _stereo(self._sensor_xy_to_dir(self.border[s_])) for s_ in self.border}
            x0 = np.concatenate([x0, np.array([ext["left"][:, 0].mean(), ext["right"][:, 0].mean(),
                                               ext["top"][:, 1].mean(), ext["bottom"][:, 1].mean()], np.float64)])
        anc = self.anchor; sg_anc = sg[anc]
        rois_T = [(inr, T[inr]) for T, inr in zip(Ts, roi_v)]
        pr = self.p
        shp, nP = sg.shape, sg.size
        nV = nP // 2
        scale = 1.0 / self.step ** 2
        c = cosphi[:-1, :-1]
        ww_c = w[:-1, :-1] ** 2
        ww_s = (w[1:-1, :-1] * cosphi[1:-1, :-1]) ** 2
        Lf = L_idx.ravel() if L_idx is not None else None

        def seq4(M):                                   # (..., 4, 2).sum(-2): ((m0 + m1) + m2) + m3
            return ((M[..., 0, :] + M[..., 1, :]) + M[..., 2, :]) + M[..., 3, :]

        def scatter(gq, idx, wts):                     # IndexBackward: index_put_(accumulate) in row-major order
            gm = gq[..., None, :] * wts[..., None]
            i = idx.ravel()
            return np.stack([np.bincount(i, gm[..., 0].ravel(), nV), np.bincount(i, gm[..., 1].ravel(), nV)], 1)

        def fg(x):
            P = x[:nP].reshape(shp)
            u, v = P[..., 0], P[..., 1]
            flat = P.reshape(-1, 2)
            # ---------------- forward (madcow.py energy(), same operations)
            du_l = u[:-1, 1:] - u[:-1, :-1]; dv_l = v[:-1, 1:] - v[:-1, :-1]
            du_p = u[1:, :-1] - u[:-1, :-1]; dv_p = v[1:, :-1] - v[:-1, :-1]
            A = dv_l + c * du_p
            B = du_l - c * dv_p
            conf = tsum(ww_c * (A * A + B * B), V)
            d2u = (u[2:, :-1] - 2 * u[1:-1, :-1]) + u[:-2, :-1]
            d2v = (v[2:, :-1] - 2 * v[1:-1, :-1]) + v[:-2, :-1]
            mu = ((u[2:, 1:] - u[2:, :-1]) - u[1:-1, 1:]) + u[1:-1, :-1]
            mv = ((v[2:, 1:] - v[2:, :-1]) - v[1:-1, 1:]) + v[1:-1, :-1]
            smo = tsum(ww_s * (((d2u * d2u + d2v * d2v) + mu * mu) + mv * mv), V)
            e = pr["w_conf"] * conf + pr["w_smooth"] * smo
            r_dvc = []
            for inr, T in rois_T:
                rd = P[inr] - T
                r_dvc.append(rd)
                e = e + pr["w_dvc"] * tsum(rd * rd, V)
            if L_idx is not None:
                q = seq4(flat[L_idx] * L_w[..., None])                # (nL, 12, 2)
                dvec = q[:, -1] - q[:, 0]
                nr = nm.norm2(dvec[:, 0], dvec[:, 1])[:, None]
                cl = np.maximum(nr, 1e-9)
                uu = dvec / cl
                n = np.stack([-uu[:, 1], uu[:, 0]], -1)               # uu @ R90.T (entries 0, +-1: exact)
                aq = q - q[:, :1]
                r = aq[..., 0] * n[:, None, 0] + aq[..., 1] * n[:, None, 1]
                e = e + pr["w_line"] * tsum(r * r, V)
            ra = P[anc] - sg_anc
            e = e + pr["w_anchor"] * tsum(ra * ra, V)
            rects = []
            if rect:
                sides = x[nP:]
                for side, i, wt in R_t:
                    k, cc = _SIDE_KC[side]
                    rr = seq4(flat[i] * wt[..., None])[:, cc] - sides[k]
                    rects.append((side, i, wt, k, cc, rr))
                    e = e + pr["w_rect"] * tsum(rr * rr, V)
            E = e * scale
            # ---------------- backward (torch formulas, torch accumulation order)
            g0 = 1.0 * scale
            gc, gs = g0 * pr["w_conf"], g0 * pr["w_smooth"]
            gE = gc * ww_c
            gA = gE * (2 * A); gB = gE * (2 * B)
            gdup = gA * c; gdvp = (-gB) * c
            Gu_c = np.zeros(shp[:2]); Gv_c = np.zeros(shp[:2])
            Gu_c[:-1, :-1] += -gdup; Gu_c[1:, :-1] += gdup; Gu_c[:-1, :-1] += -gB; Gu_c[:-1, 1:] += gB
            Gv_c[:-1, :-1] += -gdvp; Gv_c[1:, :-1] += gdvp; Gv_c[:-1, :-1] += -gA; Gv_c[:-1, 1:] += gA
            gS = gs * ww_s
            Gs = []
            for d2, m in ((d2u, mu), (d2v, mv)):
                g2 = gS * (2 * d2); gm = gS * (2 * m)
                Gx = np.zeros(shp[:2])
                Gx[1:-1, :-1] += gm; Gx[1:-1, 1:] += -gm; Gx[2:, :-1] += -gm; Gx[2:, 1:] += gm
                Gx[:-2, :-1] += g2; Gx[1:-1, :-1] += (-g2) * 2; Gx[2:, :-1] += g2
                Gs.append(Gx)
            G = np.zeros(shp)
            G[anc] += (g0 * pr["w_anchor"]) * (2 * ra)
            for (inr, _), rd in reversed(list(zip(rois_T, r_dvc))):
                G[inr] += (g0 * pr["w_dvc"]) * (2 * rd)
            G[..., 1] += Gs[1]; G[..., 0] += Gs[0]
            G[..., 1] += Gv_c; G[..., 0] += Gu_c
            Gf = np.zeros((nV, 2))
            gsides = np.zeros(4)
            gr_ = g0 * pr["w_rect"]
            for side, i, wt, k, cc, rr in reversed(rects):
                grr = gr_ * (2 * rr)
                gq = np.zeros((len(rr), 2)); gq[:, cc] = grr
                Gf += scatter(gq, i, wt)
                gsides[k] = tsum(-grr, V)
            if L_idx is not None:
                g_r = (g0 * pr["w_line"]) * (2 * r)
                grad_a = g_r[..., None] * n[:, None, :]
                g_n = tsum_outer(g_r[..., None] * aq, V)              # sum_to over the 12 points
                g_u = np.stack([g_n[:, 1], -g_n[:, 0]], -1)           # g_n @ R90
                g_dv = g_u / cl
                g_cl = (-g_u * ((dvec / cl) / cl)).sum(-1, keepdims=True)  # 2 elements: p0 + p1 (exact order)
                g_nr = np.where(nr >= 1e-9, g_cl, 0.0)
                g_dv = g_dv + g_nr * np.where(nr == 0, 0.0, dvec / nr)
                Gq = grad_a.copy()
                Gq[:, 0] += tsum_outer(-grad_a, V)
                Gq[:, 0] += -g_dv
                Gq[:, -1] += g_dv
                Gf += scatter(Gq, L_idx, L_w)
            G += Gf.reshape(shp)
            if rect:
                return E, np.concatenate([G.ravel(), gsides])
            return E, G.ravel()

        return fg, x0, nP

    # ------------------------------------------------------------------ output canvas + remap tables
    def _build_maps(self):
        P = self._P
        f = self.f
        bpts = np.concatenate([np.stack(self.border_lp[s], 1) for s in self.border])
        self._origin = np.zeros(2)
        q = self.forward_px(bpts[:, 0], bpts[:, 1])
        if self.mode == "rect":
            x0, x1, y0, y1 = self._sides[0] * f, self._sides[1] * f, self._sides[2] * f, self._sides[3] * f
        else:
            x0, y0 = q.min(0) - 2; x1, y1 = q.max(0) + 2
        if self.mode == "rect":
            W, H = int(round(x1 - x0)), int(round(y1 - y0))
        else:
            W = int(np.ceil((x1 - x0) / 16) * 16); H = int(np.ceil((y1 - y0) / 16) * 16)
        self._origin = np.array([x0 - (W - (x1 - x0)) / 2, y0 - (H - (y1 - y0)) / 2])
        Q = P * f - self._origin
        idx_img = np.full((H, W), -1, np.int32)
        # Same triangle list and order as madcow.py: for each quad (row-major) whose 4 vertices are not all outside,
        # ((r,c),(r,c+1),(r+1,c)) then ((r+1,c+1),(r+1,c),(r,c+1)).
        Vin = self.V_in
        keep = Vin[:-1, :-1] | Vin[:-1, 1:] | Vin[1:, :-1] | Vin[1:, 1:]
        r, c = np.nonzero(keep)                                       # row-major, as the original double loop
        tri_r = np.stack([np.stack([r, r, r + 1], 1), np.stack([r + 1, r + 1, r], 1)], 1).reshape(-1, 3)
        tri_c = np.stack([np.stack([c, c + 1, c], 1), np.stack([c + 1, c, c + 1], 1)], 1).reshape(-1, 3)
        tv = Q[tri_r, tri_c]                                          # (T, 3, 2)
        tl = np.stack([self.V_lam[tri_r, tri_c], self.V_phi[tri_r, tri_c]], -1)
        tv16 = np.round(tv * 16).astype(np.int32)
        for k in range(len(tv16)):
            cv2.fillConvexPoly(idx_img, tv16[k], k, lineType=cv2.LINE_8, shift=4)
        ys, xs = np.nonzero(idx_img >= 0)
        k = idx_img[ys, xs]
        A, B, C = tv[k, 0], tv[k, 1], tv[k, 2]
        pxy = np.stack([xs, ys], 1).astype(np.float64)
        v0, v1, v2 = B - A, C - A, pxy - A
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        b1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        b2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        b0 = 1 - b1 - b2
        lp = b0[:, None] * tl[k, 0] + b1[:, None] * tl[k, 1] + b2[:, None] * tl[k, 2]
        sx, sy = self._dir_to_sensor(_dirs_from_lp(lp[:, 0], lp[:, 1]))
        mx = np.full((H, W), -1, np.float32); my = np.full((H, W), -1, np.float32)
        mx[ys, xs] = sx; my[ys, xs] = sy
        inside = (mx >= 0) & (mx <= self.w - 1) & (my >= 0) & (my <= self.h - 1)
        self.map_x, self.map_y = mx, my
        self.mask = cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if self.mode == "crop":
            self._crop_to_rectangle()
        self.out_size = (self.map_x.shape[1], self.map_x.shape[0])

    def _crop_to_rectangle(self):
        m = self.mask
        H, W = m.shape
        cy, cx = np.array(np.nonzero(m)).mean(1)
        best = None
        for hw in range(8, W // 2):
            hh = hw * self.h / self.w
            x0, x1 = int(np.ceil(cx - hw)), int(np.floor(cx + hw)); y0, y1 = int(np.ceil(cy - hh)), int(np.floor(cy + hh))
            if x0 < 0 or y0 < 0 or x1 >= W or y1 >= H or not m[y0:y1 + 1, x0:x1 + 1].all():
                break
            best = (x0, y0, x1, y1)
        x0, y0, x1, y1 = best
        self.map_x = self.map_x[y0:y1 + 1, x0:x1 + 1]; self.map_y = self.map_y[y0:y1 + 1, x0:x1 + 1]
        self.mask = self.mask[y0:y1 + 1, x0:x1 + 1]
        self._origin = self._origin + np.array([x0, y0])

    # ------------------------------------------------------------------ Undistorter interface
    def undistort(self, img: np.ndarray, interp: int = cv2.INTER_CUBIC) -> np.ndarray:
        out = remap(np.asarray(img, np.float32), self.map_x, self.map_y, interp, borderMode=cv2.BORDER_REPLICATE)
        out[~self.mask] = 0
        return out

    def info(self) -> dict:
        return {"method": "MaDCoW (content-aware, per frame, numpy)", "mode": self.mode,
                "out_size_wh": list(self.out_size), "mesh": [int(self.nphi), int(self.nlam)],
                "step_deg": self.p["step_deg"],
                "note": "non-projective warp: there is no single new_K; use forward_sensor() to map sensor pixels"}
