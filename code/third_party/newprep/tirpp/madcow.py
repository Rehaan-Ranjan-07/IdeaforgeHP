"""MaDCoW: Marginal Distortion Correction for wide-angle images with arbitrary objects
(Zhang, Huang, Echevarria, DiVerdi, Hertzmann, CVPR 2025), adapted to the UAV thermal camera.

What the paper does (and what is implemented here)
---------------------------------------------------
1. The image is parameterised on the VIEW SPHERE: every pixel is a ray direction v = (lambda, phi)
   (longitude / latitude). A quad mesh covers the sphere at a fixed angular step; each vertex v_ij
   gets an output position p_ij, and the output image is the piecewise-linear map f(v) = p.
   The rays come from the calibrated lens model (K, k1, k2, p1, p2), so the lens itself is fully
   accounted for; the OUTPUT projection is what MaDCoW chooses.
2. Initial projection: stereographic (conformal, no marginal stretching).
3. Per region of interest (ROI): a linear perspective projection T_k(v) = S P_vP(v) + t whose
   optical axis v_P points at the object (Direct View Condition: an object looks undistorted when it
   is seen as if it were at the centre of a perspective picture). v_P and the similarity S, t are
   optimised so that the ROI boundary matches the stereographic surroundings (conformal loss, Eq. 2).
4. Whole-image warp: minimise   w_l E_lines + w_c E_conformal + w_s E_smooth + w_dvc E_DVC   (Eq. 6)
   with L-BFGS, starting from the exponential blend of the ROI projections and the stereographic
   projection (Eqs. 7-8). Weights 25 / 1 / 12 / 1 and c = 30 as in the paper.

Adaptations for this project (the paper is an interactive tool; this has to run per frame, unattended)
-------------------------------------------------------------------------------------------------------
* Annotations are automatic: straight lines = LSD segments of the frame's rectilinear view
  (straight in 3-D <=> straight under perspective); ROIs = compact high-contrast objects in the
  image margins (where marginal distortion is strongest), at most ``max_rois``.
* A weak anchor keeps the vertices near the optical axis at the stereographic position, which fixes
  the global scale (= ground sample distance at the image centre) and position; without it the
  conformal / smoothness / line terms are all minimised by shrinking the image.
* Output modes:
    "free" - the paper's output before cropping: every sensor pixel kept, black outside the
             (curved) image border.
    "crop" - the paper's final step: crop to the largest centred rectangle (drops the margins).
    "rect" - our extension: an extra boundary term pulls the four sensor edges onto the four sides
             of a rectangle (as in rectangling projections, Chang et al. ICCV 2013, ref. [8] of the
             paper), so the output is a full rectangle that still contains 100 % of the sensor pixels.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .geometry import Camera, Undistorter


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
    """Greedy merge of LSD segments that lie on one straight line (same direction, same offset).
    Long straight structures (roads, field edges) are split by LSD; MaDCoW needs them as ONE line,
    otherwise every piece stays straight but the whole road can still bend."""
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


# ----------------------------------------------------------------------------- numpy solver (2 Dec 2026)
# The two solves of a frame (one 6-parameter problem per ROI, one over the mesh) are small: a few thousand unknowns. Through torch autograd they
# cost seconds on the Jetson, almost all of it per-call overhead (about 150 backward passes on tiny tensors). solver="numpy" (the default) runs
# the SAME algorithm in numpy: _lbfgs_np follows torch.optim.LBFGS(lr=1, line_search_fn="strong_wolfe") statement by statement, and the energies
# below are the torch ones with their gradients written out. solver="torch" is the original code, kept as the reference the tests compare with.
def _cubic_interpolate_np(x1, f1, g1, x2, f2, g2, bounds=None):
    if bounds is not None:
        xmin_bound, xmax_bound = bounds
    else:
        xmin_bound, xmax_bound = (x1, x2) if x1 <= x2 else (x2, x1)
    d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    d2_square = d1 ** 2 - g1 * g2
    if d2_square >= 0:
        d2 = float(np.sqrt(d2_square))
        if x1 <= x2:
            min_pos = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
        else:
            min_pos = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2))
        return min(max(min_pos, xmin_bound), xmax_bound)
    return (xmin_bound + xmax_bound) / 2.0


def _strong_wolfe_np(obj_func, x, t, d, f, g, gtd, c1=1e-4, c2=0.9, tolerance_change=1e-9, max_ls=25):
    d_norm = float(np.abs(d).max())
    f_new, g_new = obj_func(x, t, d)
    ls_func_evals = 1
    gtd_new = float(g_new.dot(d))
    t_prev, f_prev, g_prev, gtd_prev = 0, f, g, gtd
    done = False
    ls_iter = 0
    while ls_iter < max_ls:
        if f_new > (f + c1 * t * gtd) or (ls_iter > 1 and f_new >= f_prev):
            bracket, bracket_f, bracket_g, bracket_gtd = [t_prev, t], [f_prev, f_new], [g_prev, g_new], [gtd_prev, gtd_new]
            break
        if abs(gtd_new) <= -c2 * gtd:
            bracket, bracket_f, bracket_g = [t], [f_new], [g_new]
            done = True
            break
        if gtd_new >= 0:
            bracket, bracket_f, bracket_g, bracket_gtd = [t_prev, t], [f_prev, f_new], [g_prev, g_new], [gtd_prev, gtd_new]
            break
        min_step = t + 0.01 * (t - t_prev)
        max_step = t * 10
        tmp = t
        t = _cubic_interpolate_np(t_prev, f_prev, gtd_prev, t, f_new, gtd_new, bounds=(min_step, max_step))
        t_prev, f_prev, g_prev, gtd_prev = tmp, f_new, g_new, gtd_new
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = float(g_new.dot(d))
        ls_iter += 1
    if ls_iter == max_ls:
        bracket, bracket_f, bracket_g = [0, t], [f, f_new], [g, g_new]
    insuf_progress = False
    low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[-1] else (1, 0)
    while not done and ls_iter < max_ls:
        if abs(bracket[1] - bracket[0]) * d_norm < tolerance_change:
            break
        t = _cubic_interpolate_np(bracket[0], bracket_f[0], bracket_gtd[0], bracket[1], bracket_f[1], bracket_gtd[1])
        eps = 0.1 * (max(bracket) - min(bracket))
        if min(max(bracket) - t, t - min(bracket)) < eps:
            if insuf_progress or t >= max(bracket) or t <= min(bracket):
                t = max(bracket) - eps if abs(t - max(bracket)) < abs(t - min(bracket)) else min(bracket) + eps
                insuf_progress = False
            else:
                insuf_progress = True
        else:
            insuf_progress = False
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = float(g_new.dot(d))
        ls_iter += 1
        if f_new > (f + c1 * t * gtd) or f_new >= bracket_f[low_pos]:
            bracket[high_pos], bracket_f[high_pos], bracket_g[high_pos], bracket_gtd[high_pos] = t, f_new, g_new, gtd_new
            low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)
        else:
            if abs(gtd_new) <= -c2 * gtd:
                done = True
            elif gtd_new * (bracket[high_pos] - bracket[low_pos]) >= 0:
                bracket[high_pos], bracket_f[high_pos], bracket_g[high_pos], bracket_gtd[high_pos] = (
                    bracket[low_pos], bracket_f[low_pos], bracket_g[low_pos], bracket_gtd[low_pos])
            bracket[low_pos], bracket_f[low_pos], bracket_g[low_pos], bracket_gtd[low_pos] = t, f_new, g_new, gtd_new
    return bracket_f[low_pos], bracket_g[low_pos], bracket[low_pos], ls_func_evals


def _lbfgs_np(fg, x0, max_iter, tolerance_grad=1e-7, tolerance_change=1e-9, history_size=100):
    """One torch.optim.LBFGS(lr=1, max_iter, line_search_fn="strong_wolfe").step in numpy (float64). fg(x) -> (energy, gradient as a NEW array).
    Returns the parameters after the step."""
    max_eval = max_iter * 5 // 4
    x = np.array(x0, np.float64)
    loss, flat_grad = fg(x)
    loss = float(loss)
    current_evals = 1
    if np.abs(flat_grad).max() <= tolerance_grad:
        return x
    old_dirs, old_stps, ro, H_diag = [], [], [], 1
    d = t = prev_flat_grad = None
    al = [None] * history_size
    n_iter = 0

    def obj_func(x_, t_, d_):
        f_, g_ = fg(x_ + t_ * d_)
        return float(f_), g_

    while n_iter < max_iter:
        n_iter += 1
        if n_iter == 1:
            d = -flat_grad
        else:
            y = flat_grad - prev_flat_grad
            s_ = d * t
            ys = float(y.dot(s_))
            if ys > 1e-10:
                if len(old_dirs) == history_size:
                    old_dirs.pop(0); old_stps.pop(0); ro.pop(0)
                old_dirs.append(y); old_stps.append(s_); ro.append(1.0 / ys)
                H_diag = ys / float(y.dot(y))
            num_old = len(old_dirs)
            q = -flat_grad
            for i in range(num_old - 1, -1, -1):
                al[i] = float(old_stps[i].dot(q)) * ro[i]
                q += old_dirs[i] * (-al[i])
            d = r = q * H_diag
            for i in range(num_old):
                be_i = float(old_dirs[i].dot(r)) * ro[i]
                r += old_stps[i] * (al[i] - be_i)
        prev_flat_grad = flat_grad.copy()
        prev_loss = loss
        t = min(1.0, 1.0 / float(np.abs(flat_grad).sum())) if n_iter == 1 else 1
        gtd = float(flat_grad.dot(d))
        if gtd > -tolerance_change:
            break
        loss, flat_grad, t, ls_func_evals = _strong_wolfe_np(obj_func, x, t, d, loss, flat_grad, gtd)
        x = x + t * d
        opt_cond = np.abs(flat_grad).max() <= tolerance_grad
        current_evals += ls_func_evals
        if n_iter == max_iter or current_evals >= max_eval or opt_cond:
            break
        if np.abs(d * t).max() <= tolerance_change:
            break
        if abs(loss - prev_loss) < tolerance_change:
            break
    return x


def _conformal_np(P, w, cosphi, rows=None):
    """MaDCoWWarper._conformal and its gradient with respect to P (numpy)."""
    u, v = P[..., 0], P[..., 1]
    du_l = u[:-1, 1:] - u[:-1, :-1]; dv_l = v[:-1, 1:] - v[:-1, :-1]
    du_p = u[1:, :-1] - u[:-1, :-1]; dv_p = v[1:, :-1] - v[:-1, :-1]
    c = cosphi[:-1, :-1]
    A = dv_l + c * du_p; B = du_l - c * dv_p
    ww = w[:-1, :-1] ** 2
    if rows is not None:
        ww = np.where(rows, ww, 0.0)
    e = float((ww * (A ** 2 + B ** 2)).sum())
    gA = 2 * ww * A; gB = 2 * ww * B
    G = np.zeros_like(P)
    gu, gv = G[..., 0], G[..., 1]
    gu[:-1, 1:] += gB; gu[:-1, :-1] -= gB; gu[1:, :-1] += c * gA; gu[:-1, :-1] -= c * gA
    gv[:-1, 1:] += gA; gv[:-1, :-1] -= gA; gv[1:, :-1] -= c * gB; gv[:-1, :-1] += c * gB
    return e, G


def _smooth_np(P, w, cosphi):
    """MaDCoWWarper._smooth and its gradient with respect to P (numpy)."""
    u, v = P[..., 0], P[..., 1]
    ww = (w[1:-1, :-1] * cosphi[1:-1, :-1]) ** 2
    G = np.zeros_like(P)
    e = 0.0
    for k, a in ((0, u), (1, v)):
        d2 = a[2:, :-1] - 2 * a[1:-1, :-1] + a[:-2, :-1]
        mx = a[2:, 1:] - a[2:, :-1] - a[1:-1, 1:] + a[1:-1, :-1]
        e += float((ww * (d2 ** 2 + mx ** 2)).sum())
        g2 = 2 * ww * d2; gm = 2 * ww * mx
        g = G[..., k]
        g[2:, :-1] += g2; g[1:-1, :-1] -= 2 * g2; g[:-2, :-1] += g2
        g[2:, 1:] += gm; g[2:, :-1] -= gm; g[1:-1, 1:] -= gm; g[1:-1, :-1] += gm
    return e, G


def _scatter2(n, idx, val):
    """Sum val (..., 2) into n rows at idx (...): the gradient of flat[idx]."""
    i = idx.ravel()
    return np.stack([np.bincount(i, weights=val[..., 0].ravel(), minlength=n), np.bincount(i, weights=val[..., 1].ravel(), minlength=n)], 1)



class MaDCoWWarper:
    """Drop-in replacement for ``geometry.Undistorter`` with a per-frame, content-aware warp.

    Call ``prepare(sensor_image)`` once per frame (the pipeline's undistort stage does it), then
    ``undistort(img)`` maps any sensor-grid image of that frame onto the output canvas.
    """

    def __init__(self, camera: Camera | None = None, mode: str = "rect", step_deg: float = 2.0,
                 margin_deg: float = 2.0, w_line: float = 25.0, w_conf: float = 1.0, w_smooth: float = 12.0,
                 w_dvc: float = 1.0, w_rect: float = 50.0, w_anchor: float = 1.0, c_blend: float = 30.0,
                 iters: int = 80, max_rois: int = 4, max_lines: int = 40, roi_min_radius: float = 0.40,
                 content_aware: bool = True, solver: str = "numpy"):
        self.camera = camera or Camera()
        self.mode = mode
        if solver not in ("numpy", "torch"):
            raise ValueError(f"solver must be 'numpy' or 'torch', got {solver!r}")
        self.solver = solver                 # "numpy": the same solves without autograd (fast); "torch": the original code (reference)
        self.p = dict(w_line=w_line, w_conf=w_conf, w_smooth=w_smooth, w_dvc=w_dvc, w_rect=w_rect,
                      w_anchor=w_anchor, c_blend=c_blend, iters=iters, max_rois=max_rois, max_lines=max_lines,
                      roi_min_radius=roi_min_radius, content_aware=content_aware, step_deg=step_deg)
        cam = self.camera
        self.K, self.D = cam.K, cam.D
        self.f = 0.5 * (cam.fx + cam.fy)
        self.w, self.h = cam.width, cam.height
        # rectilinear helper: used only to DETECT content (lines / objects) and for the reference
        self.rect = Undistorter(cam, "full_fov")
        # sensor rays
        ys, xs = np.mgrid[0:self.h, 0:self.w].astype(np.float64)
        nrm = cv2.undistortPoints(np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2), self.K, self.D).reshape(self.h, self.w, 2)
        self.sensor_dirs = np.concatenate([nrm, np.ones((self.h, self.w, 1))], -1)
        lam, phi = _lp_from_dirs(self.sensor_dirs)
        self.tan_max = float(np.hypot(nrm[..., 0], nrm[..., 1]).max()) * 1.02
        # view-sphere mesh
        s, m = np.deg2rad(step_deg), np.deg2rad(margin_deg)
        self.lams = np.arange(lam.min() - m, lam.max() + m + s, s)
        self.phis = np.arange(phi.min() - m, phi.max() + m + s, s)
        self.step = s
        L, P = np.meshgrid(self.lams, self.phis)
        self.V_lam, self.V_phi = L, P
        self.V_dir = _dirs_from_lp(L, P)
        self.V_sg = _stereo(self.V_dir)                       # (nphi, nlam, 2) normalised
        self.nphi, self.nlam = L.shape
        # which vertices see the sensor (projected into the sensor, inside the frame, sane radius)
        sx, sy = self._dir_to_sensor(self.V_dir)
        inside = (sx >= -1) & (sx <= self.w) & (sy >= -1) & (sy <= self.h)
        self.V_in = cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        # sensor border samples (for the rectangle term and for the canvas extent)
        n = 48
        bx = np.linspace(0, self.w - 1, n); by = np.linspace(0, self.h - 1, n)
        self.border = {"left": np.stack([np.zeros(n), by], 1), "right": np.stack([np.full(n, self.w - 1.0), by], 1),
                       "top": np.stack([bx, np.zeros(n)], 1), "bottom": np.stack([bx, np.full(n, self.h - 1.0)], 1)}
        self.border_lp = {k: _lp_from_dirs(self._sensor_xy_to_dir(v)) for k, v in self.border.items()}
        # centre anchor: vertices within 12 deg of the optical axis
        theta = np.arccos(np.clip(self.V_dir[..., 2], -1, 1))
        self.anchor = theta < np.deg2rad(12)
        self.mask = None
        self.log = {}
        self._P = None

    # ------------------------------------------------------------------ geometry helpers
    def _sensor_xy_to_dir(self, xy):
        nrm = cv2.undistortPoints(xy.reshape(-1, 1, 2).astype(np.float64), self.K, self.D).reshape(-1, 2)
        return np.concatenate([nrm, np.ones((len(nrm), 1))], 1)

    def _dir_to_sensor(self, d):
        shp = d.shape[:-1]
        d = d.reshape(-1, 3)
        z = d[:, 2]
        ok = z > 1e-6
        x = np.where(ok, d[:, 0] / np.where(ok, z, 1), 1e6); y = np.where(ok, d[:, 1] / np.where(ok, z, 1), 1e6)
        ok &= np.hypot(x, y) <= self.tan_max                       # the polynomial lens model folds back beyond the FOV
        pts = np.stack([np.where(ok, x, 0), np.where(ok, y, 0), np.ones_like(x)], 1)
        img, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), self.K, self.D)
        img = img.reshape(-1, 2)
        sx = np.where(ok, img[:, 0], -1e6).reshape(shp); sy = np.where(ok, img[:, 1], -1e6).reshape(shp)
        return sx, sy

    def _bilinear(self, lam, phi):
        """Indices / weights so that f(v) = sum_k w_k p[idx_k] (piecewise bilinear mesh interpolation)."""
        fc = (np.asarray(lam) - self.lams[0]) / self.step
        fr = (np.asarray(phi) - self.phis[0]) / self.step
        c0 = np.clip(np.floor(fc).astype(int), 0, self.nlam - 2); r0 = np.clip(np.floor(fr).astype(int), 0, self.nphi - 2)
        a = np.clip(fc - c0, 0, 1); b = np.clip(fr - r0, 0, 1)
        idx = np.stack([r0 * self.nlam + c0, r0 * self.nlam + c0 + 1, (r0 + 1) * self.nlam + c0, (r0 + 1) * self.nlam + c0 + 1], -1)
        wts = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], -1)
        return idx, wts

    def forward_px(self, lam, phi, P=None):
        """Output-canvas pixel position of view directions (numpy)."""
        P = self._P if P is None else P
        idx, wts = self._bilinear(lam, phi)
        flat = P.reshape(-1, 2)
        q = (flat[idx] * wts[..., None]).sum(-2)
        return q * self.f - self._origin

    def forward_sensor(self, xy):
        lam, phi = _lp_from_dirs(self._sensor_xy_to_dir(xy))
        return self.forward_px(lam, phi)

    # ------------------------------------------------------------------ content (automatic annotations)
    def _content(self, img):
        R = self.rect.undistort(np.asarray(img, np.float32))
        M = self.rect.mask
        lo, hi = np.percentile(R[M], [1, 99])
        r8 = (np.clip((R - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
        r8[~M] = 0
        nk = self.rect.new_K
        Me = cv2.erode(M.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        # straight lines (LSD on the rectilinear view)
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
                seg = _merge_collinear(seg[np.argsort(-ln)])        # a long road split by LSD -> one long line
                ln = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
                for x0, y0, x1, y1 in seg[np.argsort(-ln)][: self.p["max_lines"]]:
                    a = np.array([(x0 - nk[0, 2]) / nk[0, 0], (y0 - nk[1, 2]) / nk[1, 1], 1.0])
                    b = np.array([(x1 - nk[0, 2]) / nk[0, 0], (y1 - nk[1, 2]) / nk[1, 1], 1.0])
                    lines.append((a / np.linalg.norm(a), b / np.linalg.norm(b), (x0, y0, x1, y1)))
        # regions of interest: compact high-contrast objects in the margins
        rois = []
        Rf = r8.astype(np.float32)
        Mf = M.astype(np.float32)

        def nblur(x, s):                     # normalised (mask-aware) blur: the black canvas outside the lens is ignored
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
        # content weights per vertex (Carroll et al.: higher where there is structure)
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

    # ------------------------------------------------------------------ energies (torch)
    @staticmethod
    def _conformal(P, w, cosphi, rows=None, cols=None):
        """Eq. 2 over all quads (or a subset given by boolean mask on (nphi-1, nlam-1))."""
        u, v = P[..., 0], P[..., 1]
        du_l = u[:-1, 1:] - u[:-1, :-1]; dv_l = v[:-1, 1:] - v[:-1, :-1]          # along lambda
        du_p = u[1:, :-1] - u[:-1, :-1]; dv_p = v[1:, :-1] - v[:-1, :-1]          # along phi
        c = cosphi[:-1, :-1]
        e = (dv_l + c * du_p) ** 2 + (du_l - c * dv_p) ** 2
        ww = w[:-1, :-1] ** 2
        if rows is not None:
            return (ww * e)[rows].sum()
        return (ww * e).sum()

    @staticmethod
    def _smooth(P, w, cosphi):
        u, v = P[..., 0], P[..., 1]
        d2u = u[2:, :-1] - 2 * u[1:-1, :-1] + u[:-2, :-1]
        d2v = v[2:, :-1] - 2 * v[1:-1, :-1] + v[:-2, :-1]
        mu = u[2:, 1:] - u[2:, :-1] - u[1:-1, 1:] + u[1:-1, :-1]
        mv = v[2:, 1:] - v[2:, :-1] - v[1:-1, 1:] + v[1:-1, :-1]
        ww = (w[1:-1, :-1] * cosphi[1:-1, :-1]) ** 2
        return (ww * (d2u ** 2 + d2v ** 2 + mu ** 2 + mv ** 2)).sum()

    def _roi_projection(self, inr, w_t, cos_t, sg_t):
        """Section 4.1: optimise v_P and the similarity (a, b, t) of one ROI's linear perspective."""
        dirs = self.V_dir[inr]
        cen = dirs.mean(0); cen /= np.linalg.norm(cen)
        mid = cen + np.array([0, 0, 1.0]); mid /= np.linalg.norm(mid)      # midpoint between centre and object
        lam0, phi0 = _lp_from_dirs(mid)
        theta = np.arccos(np.clip(mid[2], -1, 1))
        t0 = _stereo(mid[None])[0]
        if self.solver == "numpy":
            return self._roi_projection_np(inr, np.asarray(w_t, np.float64), np.asarray(cos_t, np.float64), np.asarray(sg_t, np.float64),
                                           np.array([lam0, phi0, 1.0 / np.cos(theta / 2) ** 2, 0.0, t0[0], t0[1]], np.float64))
        import torch
        prm = torch.tensor([lam0, phi0, 1.0 / np.cos(theta / 2) ** 2, 0.0, t0[0], t0[1]], dtype=torch.float64, requires_grad=True)
        Vd = torch.tensor(self.V_dir, dtype=torch.float64)
        inr_t = torch.tensor(inr)
        # boundary quads: some but not all of (i,j), (i+1,j), (i,j+1) inside
        a0 = inr[:-1, :-1].astype(int) + inr[:-1, 1:].astype(int) + inr[1:, :-1].astype(int)
        bq = torch.tensor((a0 > 0) & (a0 < 3))
        opt = torch.optim.LBFGS([prm], lr=1, max_iter=60, line_search_fn="strong_wolfe")

        def T_of(prm_):
            lam, phi, a, b, tx, ty = prm_
            z = torch.stack([torch.cos(phi) * torch.sin(lam), torch.sin(phi), torch.cos(phi) * torch.cos(lam)])
            x = torch.stack([torch.cos(lam), torch.zeros((), dtype=torch.float64), -torch.sin(lam)])
            y = torch.cross(z, x, dim=0)
            pz = (Vd * z).sum(-1).clamp_min(1e-3)
            px = (Vd * x).sum(-1) / pz; py = (Vd * y).sum(-1) / pz
            return torch.stack([a * px + b * py + tx, -b * px + a * py + ty], -1)

        def closure():
            opt.zero_grad()
            T = T_of(prm)
            P = torch.where(inr_t[..., None], T, sg_t)
            e = self._conformal(P, w_t, cos_t, rows=bq)
            e.backward()
            return e
        opt.step(closure)
        with torch.no_grad():
            return T_of(prm).numpy()

    def _roi_T_np(self, prm, grad_T=None):
        """T_of of _roi_projection in numpy. With grad_T (dE/dT, same shape as T): also dE/dprm."""
        lam, phi, a, b, tx, ty = prm
        Vd = self.V_dir
        sl, cl, sp, cp = np.sin(lam), np.cos(lam), np.sin(phi), np.cos(phi)
        z = np.array([cp * sl, sp, cp * cl]); x = np.array([cl, 0.0, -sl]); y = np.cross(z, x)
        sz = (Vd * z).sum(-1); pz = np.maximum(sz, 1e-3)
        sx = (Vd * x).sum(-1); sy = (Vd * y).sum(-1)
        px = sx / pz; py = sy / pz
        T = np.stack([a * px + b * py + tx, -b * px + a * py + ty], -1)
        if grad_T is None:
            return T
        g0, g1 = grad_T[..., 0], grad_T[..., 1]
        gpx = a * g0 - b * g1; gpy = b * g0 + a * g1
        g_sz = np.where(sz >= 1e-3, -(gpx * sx + gpy * sy) / pz ** 2, 0.0)
        gx = ((gpx / pz)[..., None] * Vd).sum((0, 1)); gy = ((gpy / pz)[..., None] * Vd).sum((0, 1)); gz = (g_sz[..., None] * Vd).sum((0, 1))
        gz = gz + np.cross(x, gy); gx = gx + np.cross(gy, z)                    # y = z x x
        g_lam = gz @ np.array([cp * cl, 0.0, -cp * sl]) + gx @ np.array([-sl, 0.0, -cl])
        g_phi = gz @ np.array([-sp * sl, cp, -sp * cl])
        return T, np.array([g_lam, g_phi, (g0 * px + g1 * py).sum(), (g0 * py - g1 * px).sum(), g0.sum(), g1.sum()])

    def _roi_projection_np(self, inr, w, cosphi, sg, prm0):
        """_roi_projection's solve without autograd: the same energy, its gradient written out, the same L-BFGS (numpy)."""
        a0 = inr[:-1, :-1].astype(int) + inr[:-1, 1:].astype(int) + inr[1:, :-1].astype(int)
        bq = (a0 > 0) & (a0 < 3)
        m = inr[..., None]

        def fg(prm):
            T = self._roi_T_np(prm)
            e, G = _conformal_np(np.where(m, T, sg), w, cosphi, rows=bq)
            return e, self._roi_T_np(prm, np.where(m, G, 0.0))[1]
        return self._roi_T_np(_lbfgs_np(fg, prm0, 60))

    # ------------------------------------------------------------------ per-frame solve
    def prepare(self, img: np.ndarray) -> "MaDCoWWarper":
        t0 = time.perf_counter()
        lines, roi_v, wv, r8, rois = self._content(img)
        t1 = time.perf_counter()
        sg = self.V_sg
        use_np = self.solver == "numpy"
        if use_np:                               # no torch at all on this path
            w_t, cos_t, sg_t = wv.astype(np.float64), np.cos(self.V_phi).astype(np.float64), sg.astype(np.float64)
        else:
            import torch
            torch.set_num_threads(max(1, torch.get_num_threads()))
            w_t = torch.tensor(wv, dtype=torch.float64)
            cos_t = torch.tensor(np.cos(self.V_phi), dtype=torch.float64)
            sg_t = torch.tensor(sg, dtype=torch.float64)
        Ts = [self._roi_projection(inr, w_t, cos_t, sg_t) for inr in roi_v]
        t2 = time.perf_counter()
        # Eqs. 7-8: initial mapping = blend of the ROI projections and the stereographic projection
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
        # line terms: sample 12 points along each great-circle arc
        L_idx, L_w, L_se = [], [], []
        for a, b, _ in lines:
            om = np.arccos(np.clip(a @ b, -1, 1))
            ts = np.linspace(0, 1, 12)
            pts = np.stack([(np.sin((1 - t) * om) * a + np.sin(t * om) * b) / max(np.sin(om), 1e-9) for t in ts])
            lam, phi = _lp_from_dirs(pts)
            i, w_ = self._bilinear(lam, phi)
            L_idx.append(i); L_w.append(w_)
        rect_terms = {}
        if self.mode == "rect":
            for side, (lam, phi) in self.border_lp.items():
                rect_terms[side] = self._bilinear(lam, phi)
        sides0 = None
        if self.mode == "rect":
            ext = {s: _stereo(self._sensor_xy_to_dir(self.border[s])) for s in self.border}
            sides0 = np.array([ext["left"][:, 0].mean(), ext["right"][:, 0].mean(), ext["top"][:, 1].mean(), ext["bottom"][:, 1].mean()], np.float64)
        pr = self.p
        scale = 1.0 / self.step ** 2
        if use_np:
            wv64, cos64 = w_t, cos_t
            shape, nP, N = init.shape, init.size, init.shape[0] * init.shape[1]
            rect = self.mode == "rect"
            roi_n = [(inr, T[inr]) for T, inr in zip(Ts, roi_v)]
            Li, Lw = (np.stack(L_idx), np.stack(L_w)) if L_idx else (None, None)
            R_n = [(i, w_, *{"left": (0, 0), "right": (1, 0), "top": (2, 1), "bottom": (3, 1)}[side]) for side, (i, w_) in rect_terms.items()]
            anc_n, sg_anc_n = self.anchor, sg[self.anchor]

            def fg(xv):
                """energy() above and its gradient, for the parameters [P, sides] as one vector."""
                Pn = xv[:nP].reshape(shape)
                flat = Pn.reshape(-1, 2)
                ec, Gc = _conformal_np(Pn, wv64, cos64)
                es, Gs = _smooth_np(Pn, wv64, cos64)
                e = pr["w_conf"] * ec + pr["w_smooth"] * es
                G = pr["w_conf"] * Gc + pr["w_smooth"] * Gs
                Gf = G.reshape(-1, 2)
                for inr_, T_ in roi_n:
                    dd = Pn[inr_] - T_
                    e = e + pr["w_dvc"] * float((dd ** 2).sum())
                    G[inr_] += 2 * pr["w_dvc"] * dd
                if Li is not None:
                    q = (flat[Li] * Lw[..., None]).sum(-2)
                    dvec = q[:, -1] - q[:, 0]
                    nr = np.sqrt((dvec ** 2).sum(-1, keepdims=True))
                    nc = np.maximum(nr, 1e-9)
                    tv_ = dvec / nc
                    n = np.stack([-tv_[:, 1], tv_[:, 0]], 1)                 # tv_ @ R90.T
                    rel = q - q[:, :1]
                    res = (rel * n[:, None]).sum(-1)
                    e = e + pr["w_line"] * float((res ** 2).sum())
                    dr = 2 * pr["w_line"] * res
                    gq = dr[..., None] * n[:, None]
                    gq[:, 0] -= gq.sum(1)
                    gn = (dr[..., None] * rel).sum(1)
                    gt = np.stack([gn[:, 1], -gn[:, 0]], 1)
                    gd = np.where(nr >= 1e-9, (gt - tv_ * (tv_ * gt).sum(-1, keepdims=True)) / nc, gt / nc)
                    gq[:, -1] += gd; gq[:, 0] -= gd
                    Gf += _scatter2(N, np.broadcast_to(Li, Lw.shape), gq[..., None, :] * Lw[..., None])
                da = Pn[anc_n] - sg_anc_n
                e = e + pr["w_anchor"] * float((da ** 2).sum())
                G[anc_n] += 2 * pr["w_anchor"] * da
                gs = np.zeros(4)
                if rect:
                    sd = xv[nP:]
                    for i, w_, k, c in R_n:
                        q = (flat[i] * w_[..., None]).sum(-2)
                        r_ = q[:, c] - sd[k]
                        e = e + pr["w_rect"] * float((r_ ** 2).sum())
                        gr = 2 * pr["w_rect"] * r_
                        gq = np.zeros(q.shape); gq[:, c] = gr
                        Gf += _scatter2(N, i, gq[:, None, :] * w_[..., None])
                        gs[k] -= gr.sum()
                gvec = np.concatenate([G.ravel(), gs]) if rect else G.ravel().copy()
                return e * scale, gvec * scale

            x0 = np.concatenate([init.ravel(), sides0]) if rect else init.ravel().astype(np.float64)
            e0 = float(fg(x0)[0])
            xs_ = _lbfgs_np(fg, x0, pr["iters"])
            e1 = float(fg(xs_)[0])
            t3 = time.perf_counter()
            self._P = xs_[:nP].reshape(shape).copy()
            self._sides = xs_[nP:].copy() if rect else None
        else:
            P = torch.tensor(init, dtype=torch.float64, requires_grad=True)
            params = [P]
            if self.mode == "rect":
                sides = torch.tensor(sides0, dtype=torch.float64, requires_grad=True)
                params.append(sides)
            anc = torch.tensor(self.anchor); sg_anc = sg_t[anc]
            roi_t = [(torch.tensor(inr), torch.tensor(T[inr])) for T, inr in zip(Ts, roi_v)]
            L_idx_t = torch.tensor(np.stack(L_idx)) if L_idx else None          # (nL, 12, 4)
            L_w_t = torch.tensor(np.stack(L_w)) if L_w else None
            R_t = {s: (torch.tensor(i), torch.tensor(w_)) for s, (i, w_) in rect_terms.items()}
            R90 = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)

            def energy():
                flat = P.reshape(-1, 2)
                e = pr["w_conf"] * self._conformal(P, w_t, cos_t) + pr["w_smooth"] * self._smooth(P, w_t, cos_t)
                for inr_t, T_t in roi_t:
                    e = e + pr["w_dvc"] * ((P[inr_t] - T_t) ** 2).sum()
                if L_idx_t is not None:                                         # Eq. 4-5, all lines at once
                    q = (flat[L_idx_t] * L_w_t[..., None]).sum(-2)              # (nL, 12, 2) points on each line
                    dvec = q[:, -1] - q[:, 0]
                    n = dvec / dvec.norm(dim=-1, keepdim=True).clamp_min(1e-9) @ R90.T
                    e = e + pr["w_line"] * ((((q - q[:, :1]) * n[:, None]).sum(-1)) ** 2).sum()
                e = e + pr["w_anchor"] * ((P[anc] - sg_anc) ** 2).sum()
                if self.mode == "rect":
                    for side, (i, w_) in R_t.items():
                        q = (flat[i] * w_[..., None]).sum(-2)
                        k, c = {"left": (0, 0), "right": (1, 0), "top": (2, 1), "bottom": (3, 1)}[side]
                        e = e + pr["w_rect"] * ((q[:, c] - sides[k]) ** 2).sum()
                return e * scale                    # constant factor: numerics only, the weights' balance is unchanged

            opt = torch.optim.LBFGS(params, lr=1, max_iter=pr["iters"], line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                e = energy()
                e.backward()
                return e
            with torch.no_grad():
                e0 = float(energy())
            opt.step(closure)
            with torch.no_grad():
                e1 = float(energy())
            t3 = time.perf_counter()
            self._P = P.detach().numpy()
            self._sides = sides.detach().numpy() if self.mode == "rect" else None
        self._build_maps()
        t4 = time.perf_counter()
        self.lines, self.roi_vertices, self.rois_rect = lines, roi_v, rois
        self.log = {"madcow_content_ms": 1000 * (t1 - t0), "madcow_roi_ms": 1000 * (t2 - t1),
                    "madcow_opt_ms": 1000 * (t3 - t2), "madcow_render_ms": 1000 * (t4 - t3),
                    "madcow_n_lines": len(lines), "madcow_n_rois": len(roi_v), "madcow_E0": e0, "madcow_E1": e1}
        return self

    # ------------------------------------------------------------------ output canvas + remap tables
    def _build_maps(self):
        P = self._P
        f = self.f
        # extent of the mapped sensor
        bpts = np.concatenate([np.stack(self.border_lp[s], 1) for s in self.border])
        self._origin = np.zeros(2)
        q = self.forward_px(bpts[:, 0], bpts[:, 1])
        if self.mode == "rect":
            x0, x1, y0, y1 = self._sides[0] * f, self._sides[1] * f, self._sides[2] * f, self._sides[3] * f
        else:
            x0, y0 = q.min(0) - 2; x1, y1 = q.max(0) + 2
        if self.mode == "rect":                       # the rectangle IS the canvas: no padding
            W, H = int(round(x1 - x0)), int(round(y1 - y0))
        else:
            W = int(np.ceil((x1 - x0) / 16) * 16); H = int(np.ceil((y1 - y0) / 16) * 16)
        self._origin = np.array([x0 - (W - (x1 - x0)) / 2, y0 - (H - (y1 - y0)) / 2])
        # rasterise the mesh triangles in output space, interpolate (lambda, phi) barycentrically
        Q = P * f - self._origin
        idx_img = np.full((H, W), -1, np.int32)
        tris = []
        for r in range(self.nphi - 1):
            for c in range(self.nlam - 1):
                if not (self.V_in[r, c] or self.V_in[r, c + 1] or self.V_in[r + 1, c] or self.V_in[r + 1, c + 1]):
                    continue
                tris.append(((r, c), (r, c + 1), (r + 1, c)))
                tris.append(((r + 1, c + 1), (r + 1, c), (r, c + 1)))
        tv = np.array([[Q[a] for a in t] for t in tris])                      # (T, 3, 2)
        tl = np.array([[(self.V_lam[a], self.V_phi[a]) for a in t] for t in tris])
        for k, pts in enumerate(tv):
            cv2.fillConvexPoly(idx_img, np.round(pts * 16).astype(np.int32), int(k), lineType=cv2.LINE_8, shift=4)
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
        out = cv2.remap(np.asarray(img, np.float32), self.map_x, self.map_y, interp, borderMode=cv2.BORDER_REPLICATE)
        out[~self.mask] = 0
        return out

    def info(self) -> dict:
        return {"method": "MaDCoW (content-aware, per frame)", "mode": self.mode, "out_size_wh": list(self.out_size),
                "mesh": [int(self.nphi), int(self.nlam)], "step_deg": self.p["step_deg"],
                "note": "non-projective warp: there is no single new_K; use forward_sensor() to map sensor pixels"}
