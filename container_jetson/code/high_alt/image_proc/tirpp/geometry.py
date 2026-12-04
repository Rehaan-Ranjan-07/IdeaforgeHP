"""Lens geometry for the ideaForge thermal camera (OpenCV radial-tangential model).

The supplied coefficients are the standard OpenCV Brown-Conrady model
(k1, k2, p1, p2, k3), NOT cv2.fisheye. The notebook already established that.

Three output-canvas modes are supported:

* ``"full_fov"`` (default): keeps the original focal length f (so the ground
  sample distance stays GSD = h / f) and enlarges the canvas until every source
  pixel is kept. Nothing is cropped and nothing is down-scaled. Areas not seen
  by the sensor are flagged in the validity mask.
* ``"same_k"``: the notebook's choice. NEW_K = K on a 320x256 canvas. About 28 %
  of the source pixels fall outside the frame and are lost.
* ``"alpha"``: cv2.getOptimalNewCameraMatrix with a user-chosen alpha. Note: alpha=0 gives
  fx != fy (non-square pixels), which breaks ground-sample-distance maths.
* ``"inner_rect"``: the full-FOV result cropped to the largest centred rectangle with the
  sensor's 5:4 aspect that contains no unseen (black) pixel. f unchanged, square pixels,
  no black border; the outer corners of the field of view are cut off.

Version 7.0.0 (2026-12-04), ported from code_v7_fast ppt/preprocess/tirpp/geometry.py. Target: Python 3.10, numpy 1.26.4,
OpenCV 4.10.0.84. Changes: cv2.remap -> cv_compat.remap (OpenCV 5 numerics: exact map coordinates, not 4.x's 1/32 px);
make_undistorter's carroll_* / recdiffusion_* modes raise NotImplementedError (their modules were never shipped; the
pipeline uses MaDCoWWarper directly and never calls make_undistorter).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from high_alt.image_proc.cv_compat import remap


@dataclass
class Camera:
    fx: float = 200.2749481
    fy: float = 200.2043304
    cx: float = 158.8835449
    cy: float = 131.6855774
    k1: float = -0.256979108
    k2: float = 0.048323553
    p1: float = 0.00012196
    p2: float = 0.001473685
    k3: float = 0.0
    width: int = 320
    height: int = 256

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], np.float64)

    @property
    def D(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3], np.float64)

    @classmethod
    def from_metadata_row(cls, row) -> "Camera":
        return cls(fx=float(row["cam_fx"]), fy=float(row["cam_fy"]), cx=float(row["cam_cx"]),
                   cy=float(row["cam_cy"]), k1=float(row["cam_k1"]), k2=float(row["cam_k2"]),
                   p1=float(row["cam_p1"]), p2=float(row["cam_p2"]), k3=float(row["cam_k3"]))


@dataclass
class Undistorter:
    """Pre-computed remap tables (built once, ~1 ms per frame afterwards)."""

    camera: Camera = field(default_factory=Camera)
    mode: str = "full_fov"
    alpha: float = 0.0
    margin: int = 2

    def __post_init__(self) -> None:
        cam = self.camera
        K, D, w, h = cam.K, cam.D, cam.width, cam.height
        if self.mode == "same_k":
            new_k, size = K.copy(), (w, h)
        elif self.mode == "alpha":
            new_k, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), self.alpha, (w, h))
            size = (w, h)
        elif self.mode == "full_fov":
            # Undistort the whole sensor border to find the extent of the field of view.
            n = 400
            xs = np.linspace(0, w - 1, n)
            ys = np.linspace(0, h - 1, n)
            border = np.concatenate([
                np.stack([xs, np.zeros(n)], 1), np.stack([xs, np.full(n, h - 1)], 1),
                np.stack([np.zeros(n), ys], 1), np.stack([np.full(n, w - 1), ys], 1)])
            und = cv2.undistortPoints(border.reshape(-1, 1, 2).astype(np.float64), K, D, P=K).reshape(-1, 2)
            x0, y0 = np.floor(und.min(0)) - self.margin
            x1, y1 = np.ceil(und.max(0)) + self.margin
            # Make both sides a multiple of 16 (friendly to the CNN / diffusion denoisers).
            W = int(np.ceil((x1 - x0 + 1) / 16) * 16)
            H = int(np.ceil((y1 - y0 + 1) / 16) * 16)
            new_k = K.copy()
            new_k[0, 2] = cam.cx - x0 + (W - (x1 - x0 + 1)) / 2
            new_k[1, 2] = cam.cy - y0 + (H - (y1 - y0 + 1)) / 2
            size = (W, H)
        elif self.mode == "inner_rect":
            full = Undistorter(cam, "full_fov", margin=self.margin)
            m, cxf, cyf = full.mask, full.new_K[0, 2], full.new_K[1, 2]
            Hf, Wf = m.shape
            box = None
            for hw in range(8, Wf // 2):
                hh = hw * h / w
                x0, x1 = int(np.ceil(cxf - hw)), int(np.floor(cxf + hw))
                y0, y1 = int(np.ceil(cyf - hh)), int(np.floor(cyf + hh))
                if x0 < 0 or y0 < 0 or x1 >= Wf or y1 >= Hf or not m[y0:y1 + 1, x0:x1 + 1].all():
                    break
                box = (x0, y0, x1, y1)
            x0, y0, x1, y1 = box
            new_k = full.new_K.copy()
            new_k[0, 2] -= x0
            new_k[1, 2] -= y0
            size = (x1 - x0 + 1, y1 - y0 + 1)
        else:
            raise ValueError(f"unknown undistortion mode {self.mode}")
        self.new_K = new_k
        self.out_size = size  # (W, H)
        self.map_x, self.map_y = cv2.initUndistortRectifyMap(K, D, None, new_k, size, cv2.CV_32FC1)
        inside = ((self.map_x >= 0) & (self.map_x <= w - 1) & (self.map_y >= 0) & (self.map_y <= h - 1))
        self.mask = (cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        # Inverse map (output canvas -> sensor) for simulation and round-trip tests.
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
        pts = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
        u = cv2.undistortPoints(pts, K, D, P=new_k).reshape(h, w, 2)
        self.inv_x = u[..., 0].astype(np.float32)
        self.inv_y = u[..., 1].astype(np.float32)

    # -- forward / inverse --------------------------------------------------
    # Bicubic resampling: the undistortion round-trip test gives 41.0 dB with
    # bicubic against 39.4 dB with bilinear (Lanczos4: 40.9 dB), so it loses
    # the least detail.
    def undistort(self, img: np.ndarray, interp: int = cv2.INTER_CUBIC) -> np.ndarray:
        # BORDER_REPLICATE: the bicubic kernel must not pull black (0) into the edge pixels
        out = remap(img.astype(np.float32), self.map_x, self.map_y, interp,
                    borderMode=cv2.BORDER_REPLICATE)
        out[~self.mask] = 0
        return out

    def distort(self, img_canvas: np.ndarray, interp: int = cv2.INTER_CUBIC) -> np.ndarray:
        """Map an image in the undistorted canvas back onto the raw sensor grid."""
        return remap(img_canvas.astype(np.float32), self.inv_x, self.inv_y, interp,
                     borderMode=cv2.BORDER_REFLECT_101)

    def info(self) -> dict:
        return {"mode": self.mode, "out_size_wh": list(self.out_size), "new_K": self.new_K.tolist(),
                "valid_fraction": float(self.mask.mean()),
                "note": "Use new_K for every downstream footprint / GSD / homography computation."}


def make_undistorter(camera: Camera, mode: str = "full_fov", **kw):
    """'full_fov' | 'inner_rect' | 'same_k' | 'alpha'  -> plain lens undistortion (Undistorter);
    'madcow_rect' | 'madcow_free' | 'madcow_crop'     -> MaDCoW content-aware reprojection (per frame);
    'carroll_rect' | 'carroll_free' | 'carroll_crop'  -> Carroll et al. 2009 content-preserving projection (per frame);
    'recdiffusion_cdm' | 'recdiffusion_mdm'           -> RecDiffusion rectangling of the full_fov image (GPU, per frame)."""
    if mode.startswith("madcow"):
        from high_alt.image_proc.tirpp.madcow import MaDCoWWarper
        return MaDCoWWarper(camera, mode=mode.split("_", 1)[1] if "_" in mode else "rect", **kw)
    if mode.startswith("carroll"):                     # Carroll et al. SIGGRAPH 2009: carroll_rect | carroll_free | carroll_crop
        raise NotImplementedError(f"undistortion mode {mode!r} needs tirpp/carroll.py, which is not shipped in code_v7_fast")
    if mode.startswith("recdiffusion"):                # RecDiffusion CVPR 2024: recdiffusion_cdm | recdiffusion_mdm
        raise NotImplementedError(f"undistortion mode {mode!r} needs tirpp/recdiffusion.py, which is not shipped in code_v7_fast")
    return Undistorter(camera, mode=mode, **kw)
