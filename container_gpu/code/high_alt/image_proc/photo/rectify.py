"""Warp a UAV frame into a north-up, metric, top-down "PPT image".

The output grid is a Window: ground sample distance (m/px) and the pixel where the point directly below the UAV lands
(N = E = 0); after matching to a map, that pixel's map location is the UAV position. rectify() builds a per-pixel
cv2.remap lookup (output pixel -> ground point -> camera ray -> distorted source pixel), so lens distortion takes one
interpolation and rays behind the camera or too oblique are masked.

Bilinear remaps use cv_compat.remap (OpenCV 5 exact-coordinate numerics on 4.x); inputs that it does not cover (colour,
uint8, cubic on uint16) and INTER_NEAREST stay on cv2.remap.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from high_alt.image_proc import cv_compat
from high_alt.image_proc.photo.camera import Camera
from high_alt.image_proc.photo.geometry import pixel_to_ground, ground_to_pixel


@dataclass(frozen=True)
class Window:
    """Define a north-up output grid that maps pixel centres (col, row) to ground offsets (N, E) from an origin."""
    gsd: float
    width: int
    height: int
    col0: float  # column of N = E = 0
    row0: float  # row of N = E = 0

    @property
    def A(self) -> np.ndarray:
        return ortho_matrix(self.gsd, self.col0, self.row0)

    def ne_to_px(self, ne) -> np.ndarray:
        """Convert ground offsets (n, 2) [N, E] to pixel coordinates (n, 2) [col, row]."""
        ne = np.asarray(ne, float).reshape(-1, 2)
        return np.column_stack([ne[:, 1] / self.gsd + self.col0, -ne[:, 0] / self.gsd + self.row0])

    def px_to_ne(self, px) -> np.ndarray:
        """Convert pixel coordinates (n, 2) [col, row] to ground offsets (n, 2) [N, E]."""
        px = np.asarray(px, float).reshape(-1, 2)
        return np.column_stack([-(px[:, 1] - self.row0) * self.gsd, (px[:, 0] - self.col0) * self.gsd])

    def grid_ne(self):
        """Return the N and E offsets of every pixel centre."""
        cols, rows = np.meshgrid(np.arange(self.width, dtype=float), np.arange(self.height, dtype=float))
        return -(rows - self.row0) * self.gsd, (cols - self.col0) * self.gsd

    @property
    def origin_px(self) -> np.ndarray:
        """Return the pixel (col, row) of N = E = 0."""
        return np.array([self.col0, self.row0])

    @staticmethod
    def centered(gsd: float, width: int, height: int) -> "Window":
        """Return a window whose origin is at its centre."""
        return Window(gsd, width, height, (width - 1) / 2.0, (height - 1) / 2.0)

    @staticmethod
    def from_bounds(gsd: float, n_min: float, n_max: float, e_min: float, e_max: float,
                    max_size: int = 8192) -> "Window":
        """Return the window covering a ground box [N range] x [E range] (m from the origin); raise above max_size."""
        w = int(np.ceil((e_max - e_min) / gsd)) + 1
        h = int(np.ceil((n_max - n_min) / gsd)) + 1
        if max(w, h) > max_size:
            raise ValueError(f"window {w}x{h} px exceeds max_size={max_size}; raise gsd or limit off-nadir")
        return Window(gsd, w, h, -e_min / gsd, n_max / gsd)

    def shifted(self, dn: float, de: float) -> "Window":
        """Return the same grid with the origin moved so that the old ground point (dn, de) becomes (0, 0)."""
        return Window(self.gsd, self.width, self.height, self.col0 + de / self.gsd, self.row0 - dn / self.gsd)

    def padded(self, margin_m: float) -> "Window":
        """Return the window enlarged by margin_m (rounded up to whole pixels) on every side."""
        m = int(np.ceil(margin_m / self.gsd))
        return Window(self.gsd, self.width + 2 * m, self.height + 2 * m, self.col0 + m, self.row0 + m)


def footprint_ne(cam: Camera, R_nc: np.ndarray, h_agl: float, max_off_nadir_deg: float = 60.0,
                 n: int = 48) -> np.ndarray:
    """Return ground points (k, 2) [N, E] spanning the usable footprint (image area clipped by the off-nadir limit)."""
    us, vs = np.linspace(0, cam.width - 1, n), np.linspace(0, cam.height - 1, n)
    uu, vv = np.meshgrid(us, vs)
    ne = pixel_to_ground(np.column_stack([uu.ravel(), vv.ravel()]), cam, R_nc, h_agl)
    rmax = h_agl * np.tan(np.radians(max_off_nadir_deg))
    ok = np.isfinite(ne).all(1) & (np.hypot(ne[:, 0], ne[:, 1]) <= rmax)
    pts = [ne[ok]]
    # Points of the off-nadir circle that the camera sees
    a = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    circ = np.column_stack([rmax * np.cos(a), rmax * np.sin(a)])
    uv, valid = ground_to_pixel(circ, cam, R_nc, h_agl)
    pts.append(circ[valid & cam.in_image(uv)])
    return np.concatenate(pts) if len(pts) else np.zeros((0, 2))


def footprint_window(cam: Camera, R_nc: np.ndarray, h_agl: float, gsd: float,
                     max_off_nadir_deg: float = 60.0, margin_m: float = 0.0,
                     include_uav: bool = False, max_size: int = 8192) -> Window:
    """Return a tight north-up window around the footprint; the UAV pixel may lie outside it."""
    pts = footprint_ne(cam, R_nc, h_agl, max_off_nadir_deg)
    if include_uav:
        pts = np.vstack([pts, [[0.0, 0.0]]])
    if len(pts) == 0:
        raise ValueError("camera sees no ground within the off-nadir limit")
    n_min, e_min = pts.min(0) - margin_m
    n_max, e_max = pts.max(0) + margin_m
    return Window.from_bounds(gsd, n_min, n_max, e_min, e_max, max_size)


def rectify_maps(cam: Camera, R_nc: np.ndarray, h_agl: float, window: Window,
                 max_off_nadir_deg: float = 60.0, grid_step: int = 8):
    """Build the cv2.remap lookup maps and a validity mask.

    A pixel is valid when its ground point is in front of the camera and inside the lens range, inside the source image
    and within max_off_nadir_deg of nadir. grid_step > 1 computes the smooth mapping every grid_step pixels and
    interpolates bilinearly in between (sub-0.1 px error, several times faster).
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
        mx, my = cv_compat.remap_multi((mx, my), fc, fr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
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
    """Warp `img` onto `window`; return (ppt_img, valid_mask). Accepts uint8, uint16 or float32, greyscale or colour."""
    if img.shape[1] != cam.width or img.shape[0] != cam.height:
        raise ValueError(f"image {img.shape[1]}x{img.shape[0]} != camera {cam.width}x{cam.height}")
    map_x, map_y, valid = rectify_maps(cam, R_nc, h_agl, window, max_off_nadir_deg, grid_step)
    rm = cv_compat.remap if cv_compat.supported(img, interp, cv2.BORDER_CONSTANT) else cv2.remap
    out = rm(img, map_x, map_y, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out[~valid] = 0
    return out, valid

