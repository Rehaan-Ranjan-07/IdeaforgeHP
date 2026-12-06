"""Camera model: maps 3D directions in the camera frame to pixels and back.

Camera frame (OpenCV): x = image right, y = image down, z = out of the lens.
Two lens models, both with OpenCV's coefficient conventions:
  * "pinhole": radial-tangential, dist = (k1, k2, p1, p2[, k3[, k4, k5, k6]])
  * "fisheye": equidistant + polynomial, dist = (k1, k2, k3, k4)  (cv2.fisheye)

Projection and un-projection are written in numpy so that rays behind the camera
and rays outside the lens model's valid range are flagged instead of silently
producing ghost pixels. Only numpy is needed here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple = ()
    model: str = "pinhole"

    # ------------------------------------------------------------------ basics
    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], float)

    @property
    def D(self) -> np.ndarray:
        d = np.zeros(4 if self.model == "fisheye" else 8)
        d[: len(self.dist)] = self.dist
        return d

    @property
    def has_distortion(self) -> bool:
        return bool(np.any(np.asarray(self.dist, float) != 0))

    @property
    def is_ideal(self) -> bool:
        """True for a distortion-free pinhole (projection is a plain matrix multiply)."""
        return self.model == "pinhole" and not self.has_distortion

    @property
    def size(self) -> tuple[int, int]:
        return (self.width, self.height)

    def hfov_deg(self) -> float:
        """Horizontal field of view across the image centre row."""
        rays = self.unproject(np.array([[-0.5, self.cy], [self.width - 0.5, self.cy]]))
        a = np.degrees(np.arctan2(rays[:, 0], rays[:, 2]))
        return float(a[1] - a[0])

    # ------------------------------------------------------- resize / crop
    def scaled(self, sx: float, sy: float | None = None) -> "Camera":
        """Camera after cv2.resize by factors (sx, sy). Pixel centres: u' = (u + 0.5) s - 0.5."""
        sy = sx if sy is None else sy
        return replace(
            self,
            width=int(round(self.width * sx)),
            height=int(round(self.height * sy)),
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=(self.cx + 0.5) * sx - 0.5,
            cy=(self.cy + 0.5) * sy - 0.5,
        )

    def cropped(self, x0: int, y0: int, w: int, h: int) -> "Camera":
        return replace(self, width=w, height=h, cx=self.cx - x0, cy=self.cy - y0)

    # ------------------------------------------------- distortion functions
    def _distort_normalized(self, x, y):
        """Undistorted normalized coords (x = X/Z, y = Y/Z) -> distorted normalized coords."""
        if self.is_ideal:
            return x, y
        if self.model == "fisheye":
            k1, k2, k3, k4 = self.D
            r = np.hypot(x, y)
            th = np.arctan(r)
            th2 = th * th
            thd = th * (1 + th2 * (k1 + th2 * (k2 + th2 * (k3 + th2 * k4))))
            s = np.where(r > 1e-12, thd / np.maximum(r, 1e-12), 1.0)
            return x * s, y * s
        k1, k2, p1, p2, k3, k4, k5, k6 = self.D
        r2 = x * x + y * y
        radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return xd, yd

    @cached_property
    def max_valid_radius(self) -> float:
        """Largest undistorted radius r = tan(angle off-axis) where the lens model is monotonic.

        Beyond it a strongly negative k1 makes the model fold back, so rays far outside the
        field of view would land inside the image. We treat those rays as invalid.
        """
        if self.model == "fisheye":
            r = np.tan(np.radians(np.linspace(0, 89.9, 4000)))
        else:
            r = np.linspace(0, 20, 20000)
        if self.is_ideal:
            return float("inf")
        xd, _ = self._distort_normalized(r, np.zeros_like(r))
        bad = np.nonzero(np.diff(xd) <= 0)[0]
        return float(r[bad[0]]) if len(bad) else float(r[-1])

    # ----------------------------------------------------- project / unproject
    def project(self, X: np.ndarray):
        """Camera-frame points/directions (..., 3) -> pixels (..., 2), valid (...,) bool.

        valid is False for rays behind the camera or outside the lens model's valid range.
        It does NOT check whether the pixel falls inside the image (see in_image()).
        """
        X = np.asarray(X, float)
        z = X[..., 2]
        valid = z > 1e-9
        zs = np.where(valid, z, 1.0)
        x, y = X[..., 0] / zs, X[..., 1] / zs
        valid &= np.hypot(x, y) < self.max_valid_radius
        xd, yd = self._distort_normalized(x, y)
        uv = np.stack([self.fx * xd + self.cx, self.fy * yd + self.cy], axis=-1)
        return uv, valid

    def in_image(self, uv: np.ndarray, border: float = 0.0) -> np.ndarray:
        u, v = uv[..., 0], uv[..., 1]
        return (u >= border) & (u <= self.width - 1 - border) & (v >= border) & (v <= self.height - 1 - border)

    def unproject(self, uv: np.ndarray, iters: int = 30) -> np.ndarray:
        """Pixels (..., 2) -> undistorted rays (..., 3) with z = 1 (i.e. [x, y, 1])."""
        uv = np.asarray(uv, float)
        xd = (uv[..., 0] - self.cx) / self.fx
        yd = (uv[..., 1] - self.cy) / self.fy
        if self.is_ideal:
            return np.stack([xd, yd, np.ones_like(xd)], axis=-1)
        if self.model == "fisheye":
            k1, k2, k3, k4 = self.D
            thd = np.hypot(xd, yd)
            th = thd.copy()
            for _ in range(iters):  # Newton on theta_d(theta) = thd
                t2 = th * th
                f = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - thd
                df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
                th = th - f / np.where(np.abs(df) > 1e-12, df, 1e-12)
            th = np.clip(th, 0, np.radians(89.9))
            r = np.tan(th)
            s = np.where(thd > 1e-12, r / np.maximum(thd, 1e-12), 1.0)
            return np.stack([xd * s, yd * s, np.ones_like(xd)], axis=-1)
        # pinhole radial-tangential: Gauss-Newton with a numerical 2x2 Jacobian
        x, y = xd.copy(), yd.copy()
        eps = 1e-7
        for _ in range(iters):
            fx_, fy_ = self._distort_normalized(x, y)
            ex, ey = fx_ - xd, fy_ - yd
            a1, a2 = self._distort_normalized(x + eps, y)
            b1, b2 = self._distort_normalized(x, y + eps)
            j11, j21 = (a1 - fx_) / eps, (a2 - fy_) / eps
            j12, j22 = (b1 - fx_) / eps, (b2 - fy_) / eps
            det = j11 * j22 - j12 * j21
            det = np.where(np.abs(det) > 1e-12, det, 1e-12)
            x = x - (j22 * ex - j12 * ey) / det
            y = y - (-j21 * ex + j11 * ey) / det
        return np.stack([x, y, np.ones_like(x)], axis=-1)


def pinhole_like(cam: Camera, max_off_axis_deg: float | None = None) -> Camera:
    """Distortion-free camera with the same focal length.

    If max_off_axis_deg is given, the canvas is enlarged (if needed) so it covers the
    source image up to that off-axis angle. Used to undistort wide-FOV frames.
    """
    if max_off_axis_deg is None:
        return replace(cam, dist=(), model="pinhole")
    border = np.concatenate([
        np.stack([np.linspace(0, cam.width - 1, 64), np.zeros(64)], 1),
        np.stack([np.linspace(0, cam.width - 1, 64), np.full(64, cam.height - 1)], 1),
        np.stack([np.zeros(64), np.linspace(0, cam.height - 1, 64)], 1),
        np.stack([np.full(64, cam.width - 1), np.linspace(0, cam.height - 1, 64)], 1),
    ])
    rays = cam.unproject(border)
    rmax = np.tan(np.radians(max_off_axis_deg))
    r = np.hypot(rays[:, 0], rays[:, 1])
    rays[:, :2] *= np.minimum(1.0, rmax / np.maximum(r, 1e-12))[:, None]
    u = cam.fx * rays[:, 0]
    v = cam.fy * rays[:, 1]
    half_w = max(np.abs(u).max(), (cam.width - 1) / 2)
    half_h = max(np.abs(v).max(), (cam.height - 1) / 2)
    w, h = int(np.ceil(2 * half_w)) + 1, int(np.ceil(2 * half_h)) + 1
    return Camera(w, h, cam.fx, cam.fy, (w - 1) / 2, (h - 1) / 2, (), "pinhole")
