"""Warp a UAV frame into a north-up, metric, top-down "PPT image".

The output grid is defined by a Window: ground sample distance (metres/pixel) and the pixel
where the point directly below the UAV lands (N = E = 0). After the PPT image is matched to a
map, the map location of that pixel is the UAV position.

rectify() builds the warp as a per-pixel lookup (cv2.remap): output pixel -> ground point ->
camera ray -> distorted source pixel. That handles lens distortion (pinhole or fisheye) in one
interpolation step and lets us mask rays that are behind the camera or too oblique.
rectify_homography() is the brief's single-homography version (only exact for undistorted input).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Camera
from .geometry import ground_homography, ortho_matrix, pixel_to_ground, ground_to_pixel


@dataclass(frozen=True)
class Window:
    """North-up output grid. Pixel (col, row) centre <-> ground (N, E) relative to an origin."""
    gsd: float
    width: int
    height: int
    col0: float  # column of N = E = 0
    row0: float  # row of N = E = 0

    @property
    def A(self) -> np.ndarray:
        return ortho_matrix(self.gsd, self.col0, self.row0)

    def ne_to_px(self, ne) -> np.ndarray:
        ne = np.asarray(ne, float).reshape(-1, 2)
        return np.column_stack([ne[:, 1] / self.gsd + self.col0, -ne[:, 0] / self.gsd + self.row0])

    def px_to_ne(self, px) -> np.ndarray:
        px = np.asarray(px, float).reshape(-1, 2)
        return np.column_stack([-(px[:, 1] - self.row0) * self.gsd, (px[:, 0] - self.col0) * self.gsd])

    def grid_ne(self):
        cols, rows = np.meshgrid(np.arange(self.width, dtype=float), np.arange(self.height, dtype=float))
        return -(rows - self.row0) * self.gsd, (cols - self.col0) * self.gsd

    @property
    def origin_px(self) -> np.ndarray:
        return np.array([self.col0, self.row0])

    @staticmethod
    def centered(gsd: float, width: int, height: int) -> "Window":
        return Window(gsd, width, height, (width - 1) / 2.0, (height - 1) / 2.0)

    @staticmethod
    def from_bounds(gsd: float, n_min: float, n_max: float, e_min: float, e_max: float,
                    max_size: int = 8192) -> "Window":
        """Window covering a ground box [N range] x [E range] (metres relative to the origin)."""
        w = int(np.ceil((e_max - e_min) / gsd)) + 1
        h = int(np.ceil((n_max - n_min) / gsd)) + 1
        if max(w, h) > max_size:
            raise ValueError(f"window {w}x{h} px exceeds max_size={max_size}; raise gsd or limit off-nadir")
        return Window(gsd, w, h, -e_min / gsd, n_max / gsd)

    def shifted(self, dn: float, de: float) -> "Window":
        """Same grid, origin moved: ground point (dn, de) in old coords becomes (0, 0)."""
        return Window(self.gsd, self.width, self.height, self.col0 + de / self.gsd, self.row0 - dn / self.gsd)

    def padded(self, margin_m: float) -> "Window":
        m = int(np.ceil(margin_m / self.gsd))
        return Window(self.gsd, self.width + 2 * m, self.height + 2 * m, self.col0 + m, self.row0 + m)


# ----------------------------------------------------------------------------- footprint
def footprint_ne(cam: Camera, R_nc: np.ndarray, h_agl: float, max_off_nadir_deg: float = 60.0,
                 n: int = 48) -> np.ndarray:
    """Ground points (k, 2) [N, E] spanning the usable footprint (image area, clipped by off-nadir)."""
    us, vs = np.linspace(0, cam.width - 1, n), np.linspace(0, cam.height - 1, n)
    uu, vv = np.meshgrid(us, vs)
    ne = pixel_to_ground(np.column_stack([uu.ravel(), vv.ravel()]), cam, R_nc, h_agl)
    rmax = h_agl * np.tan(np.radians(max_off_nadir_deg))
    ok = np.isfinite(ne).all(1) & (np.hypot(ne[:, 0], ne[:, 1]) <= rmax)
    pts = [ne[ok]]
    # Points on the off-nadir circle that the camera actually sees
    a = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    circ = np.column_stack([rmax * np.cos(a), rmax * np.sin(a)])
    uv, valid = ground_to_pixel(circ, cam, R_nc, h_agl)
    pts.append(circ[valid & cam.in_image(uv)])
    return np.concatenate(pts) if len(pts) else np.zeros((0, 2))


def footprint_polygon(cam: Camera, R_nc: np.ndarray, h_agl: float, n: int = 20) -> np.ndarray:
    """Ground outline of the image border (no off-nadir clipping); NaN rows where rays miss."""
    W, H = cam.width - 1, cam.height - 1
    t = np.linspace(0, 1, n, endpoint=False)
    border = np.concatenate([
        np.column_stack([t * W, np.zeros(n)]), np.column_stack([np.full(n, W), t * H]),
        np.column_stack([(1 - t) * W, np.full(n, H)]), np.column_stack([np.zeros(n), (1 - t) * H]),
    ])
    return pixel_to_ground(border, cam, R_nc, h_agl)


def footprint_window(cam: Camera, R_nc: np.ndarray, h_agl: float, gsd: float,
                     max_off_nadir_deg: float = 60.0, margin_m: float = 0.0,
                     include_uav: bool = False, max_size: int = 8192) -> Window:
    """Tight north-up window around the usable footprint. The UAV pixel may lie outside it."""
    pts = footprint_ne(cam, R_nc, h_agl, max_off_nadir_deg)
    if include_uav:
        pts = np.vstack([pts, [[0.0, 0.0]]])
    if len(pts) == 0:
        raise ValueError("camera sees no ground within the off-nadir limit")
    n_min, e_min = pts.min(0) - margin_m
    n_max, e_max = pts.max(0) + margin_m
    return Window.from_bounds(gsd, n_min, n_max, e_min, e_max, max_size)


# ----------------------------------------------------------------------------- rectify
def rectify_maps(cam: Camera, R_nc: np.ndarray, h_agl: float, window: Window,
                 max_off_nadir_deg: float = 60.0, grid_step: int = 8):
    """Lookup maps for cv2.remap plus the validity mask.

    A pixel is valid if its ground point is (1) in front of the camera and inside the lens
    model's range, (2) inside the source image, (3) within max_off_nadir_deg of straight down.

    grid_step > 1: the (smooth) mapping is computed exactly every grid_step output pixels and
    bilinearly interpolated in between (sub-0.1 px error, several times faster).
    """
    s = max(1, int(grid_step))
    gw = (window.width - 1 + s - 1) // s + 1
    gh = (window.height - 1 + s - 1) // s + 1
    cols, rows = np.meshgrid(np.arange(gw, dtype=float) * s, np.arange(gh, dtype=float) * s)
    N = -(rows - window.row0) * window.gsd
    E = (cols - window.col0) * window.gsd
    p_ned = np.stack([N, E, np.full_like(N, h_agl)], axis=-1)
    uv, ok = cam.project(p_ned @ R_nc)
    mx = np.where(ok, uv[..., 0], -1e4).astype(np.float32)
    my = np.where(ok, uv[..., 1], -1e4).astype(np.float32)
    if s > 1:
        ok = cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE)
        fc, fr = np.meshgrid(np.arange(window.width, dtype=np.float32) / s,
                             np.arange(window.height, dtype=np.float32) / s)
        mx = cv2.remap(mx, fc, fr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        my = cv2.remap(my, fc, fr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ok = cv2.remap(ok, fc, fr, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) > 0
        Nf, Ef = window.grid_ne()
    else:
        Nf, Ef = N, E
    valid = ok & (mx >= 0) & (mx <= cam.width - 1) & (my >= 0) & (my <= cam.height - 1)
    valid &= np.hypot(Nf, Ef) <= h_agl * np.tan(np.radians(max_off_nadir_deg))
    mx[~valid] = -10
    my[~valid] = -10
    return mx, my, valid


def rectify(img: np.ndarray, cam: Camera, R_nc: np.ndarray, h_agl: float, window: Window,
            max_off_nadir_deg: float = 60.0, interp: int = cv2.INTER_LINEAR, grid_step: int = 8):
    """Returns (ppt_img, valid_mask). Works for uint8 / uint16 / float32, gray or colour."""
    if img.shape[1] != cam.width or img.shape[0] != cam.height:
        raise ValueError(f"image {img.shape[1]}x{img.shape[0]} != camera {cam.width}x{cam.height}")
    map_x, map_y, valid = rectify_maps(cam, R_nc, h_agl, window, max_off_nadir_deg, grid_step)
    out = cv2.remap(img, map_x, map_y, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out[~valid] = 0
    return out, valid


def rectify_homography(img_undistorted: np.ndarray, K: np.ndarray, R_nc: np.ndarray, h_agl: float,
                       window: Window, interp: int = cv2.INTER_LINEAR):
    """Brief's version: one warpPerspective. Input must already be undistorted with matrix K.

    Returns (ppt_img, inside_mask, H_total). Does not apply the in-front / off-nadir masks.
    """
    H = window.A @ ground_homography(K, R_nc, h_agl)
    size = (window.width, window.height)
    out = cv2.warpPerspective(img_undistorted, H, size, flags=interp, borderValue=0)
    inside = cv2.warpPerspective(np.ones(img_undistorted.shape[:2], np.uint8), H, size,
                                 flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)
    return out, inside, H


def undistort(img: np.ndarray, cam: Camera, out_cam: Camera, interp: int = cv2.INTER_LINEAR):
    """Resample a distorted frame into a distortion-free camera out_cam (same orientation)."""
    cols, rows = np.meshgrid(np.arange(out_cam.width, dtype=float), np.arange(out_cam.height, dtype=float))
    rays = out_cam.unproject(np.stack([cols, rows], -1))
    uv, valid = cam.project(rays)
    valid &= cam.in_image(uv)
    mx = np.where(valid, uv[..., 0], -10).astype(np.float32)
    my = np.where(valid, uv[..., 1], -10).astype(np.float32)
    out = cv2.remap(img, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out[~valid] = 0
    return out, valid


def prescale(img: np.ndarray, cam: Camera, h_agl: float, gsd_out: float, oversample: float = 1.25):
    """Shrink a high-resolution frame so its nadir GSD is about gsd_out / oversample (anti-aliasing).

    Returns (img, cam) unchanged if the frame is already coarse enough.
    """
    gsd_src = h_agl / cam.fx
    s = gsd_src * oversample / gsd_out
    if s >= 1.0:
        return img, cam
    w, h = int(round(cam.width * s)), int(round(cam.height * s))
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return small, cam.scaled(w / cam.width, h / cam.height)
