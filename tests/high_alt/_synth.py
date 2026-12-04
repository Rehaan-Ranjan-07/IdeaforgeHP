"""Synthetic test data: an aerial-looking ground texture and a renderer for UAV frames.

Lets us test PPT end-to-end with exact ground truth and a camera like the problem
statement's (320x256, 92 deg HFOV, hard-mounted, airframe tilt), before real data exists.


Ported to high_alt 7.0.0: imports only (ppt.photo -> high_alt.image_proc.photo).
"""
from __future__ import annotations

import cv2
import numpy as np

from high_alt.image_proc.photo.camera import Camera
from high_alt.image_proc.photo.rectify import Window


def ps_camera_guess() -> Camera:
    """Guess of the PS thermal camera until the real intrinsics arrive.

    The PS says 320x256 and 92 deg HFOV, and its sigma example implies f ~ 200 px. An
    equidistant fisheye (r = f * theta) with f = 200 gives exactly 92 deg across 320 px
    (200 * 0.803 rad = 160.6 px), so we model it as cv2.fisheye with zero coefficients.
    """
    return Camera(320, 256, 200.0, 200.0, 159.5, 127.5, (0.0, 0.0, 0.0, 0.0), "fisheye")


# ----------------------------------------------------------------------------- texture
def make_texture(size: int = 6000, seed: int = 0) -> np.ndarray:
    """Procedural farmland/village texture, uint8 gray, size x size pixels."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float32)
    for k, w in [(8, 0.35), (40, 0.25), (160, 0.15)]:  # low-frequency brightness variation
        small = rng.random((k, k)).astype(np.float32)
        img += w * cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    area = (size / 1000.0) ** 2
    # fields: rotated rectangles with their own gray level, some with crop rows
    for _ in range(int(900 * area)):
        c = rng.uniform(0, size, 2)
        w, h = rng.uniform(30, 260, 2)
        ang = rng.uniform(0, 180)
        pts = cv2.boxPoints(((c[0], c[1]), (w, h), ang)).astype(np.int32)
        level = rng.uniform(0.1, 0.9)
        x0, y0 = pts.min(0).clip(0, size - 1)
        x1, y1 = pts.max(0).clip(0, size - 1)
        if rng.random() < 0.35 and x1 > x0 and y1 > y0:
            layer = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
            cv2.fillPoly(layer, [pts - np.array([x0, y0], np.int32)], 1)
            yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
            a = np.radians(ang)
            stripes = 0.08 * np.sin(2 * np.pi * (xx * np.cos(a) + yy * np.sin(a)) / rng.uniform(3, 10))
            sub = layer > 0
            region = img[y0:y1 + 1, x0:x1 + 1]
            region[sub] = level + stripes[sub]
        else:
            cv2.fillPoly(img, [pts], float(level))
    # roads
    for _ in range(int(25 * area)):
        n = rng.integers(3, 8)
        p = np.cumsum(rng.normal(0, 250, (n, 2)), 0) + rng.uniform(0, size, 2)
        cv2.polylines(img, [p.astype(np.int32)], False, float(rng.choice([0.95, 0.15])),
                      int(rng.integers(3, 10)), cv2.LINE_AA)
    # villages: clusters of buildings with shadows
    for _ in range(int(12 * area)):
        c = rng.uniform(0, size, 2)
        for _ in range(int(rng.integers(10, 60))):
            p = c + rng.normal(0, 60, 2)
            w, h = rng.uniform(6, 28, 2)
            box = cv2.boxPoints(((p[0], p[1]), (w, h), rng.uniform(0, 90))).astype(np.int32)
            cv2.fillPoly(img, [box + np.array([3, 3], np.int32)], 0.05)
            cv2.fillPoly(img, [box], float(rng.uniform(0.6, 1.0)))
    # trees
    for _ in range(int(6000 * area)):
        p = rng.uniform(0, size, 2).astype(int)
        cv2.circle(img, (int(p[0]), int(p[1])), int(rng.integers(2, 6)), float(rng.uniform(0.0, 0.25)), -1)
    img += rng.normal(0, 0.03, img.shape).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    lo, hi = np.percentile(img, [0.5, 99.5])
    return np.clip((img - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


class TextureMap:
    """North-up map image with known GSD; ground origin (N = E = 0) at the image centre."""

    def __init__(self, img: np.ndarray, gsd: float):
        self.levels = [img]
        while min(self.levels[-1].shape[:2]) > 64:
            self.levels.append(cv2.pyrDown(self.levels[-1]))
        self.gsd = gsd
        self.h, self.w = img.shape[:2]

    @property
    def extent_m(self):
        return self.w * self.gsd, self.h * self.gsd

    def _lookup(self, N, E, sample_gsd):
        lvl = int(np.clip(np.floor(np.log2(max(sample_gsd / self.gsd, 1.0))), 0, len(self.levels) - 1))
        g = self.gsd * 2 ** lvl
        src = self.levels[lvl]
        c0, r0 = (self.w - 1) / 2.0, (self.h - 1) / 2.0
        col = (E / self.gsd + c0 + 0.5) / 2 ** lvl - 0.5
        row = (-N / self.gsd + r0 + 0.5) / 2 ** lvl - 0.5
        out = cv2.remap(src, col.astype(np.float32), row.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
        valid = (col >= 0) & (row >= 0) & (col <= src.shape[1] - 1) & (row <= src.shape[0] - 1)
        return out, valid

    def sample(self, window: Window):
        N, E = window.grid_ne()
        return self._lookup(N, E, window.gsd)


def thermal_like(img: np.ndarray, rng, flip_bias: float | None = None) -> np.ndarray:
    """Turn a daytime grayscale map patch into a rough heat-camera look (uint8 in/out):
    blurrier detail, bright<->dark swaps in random patches (e.g. water warm at night), and a random
    tone curve. Camera-side effects (lens shading, noise) are added after rendering."""
    f = img.astype(np.float32) / 255.0
    h, w = f.shape[:2]
    f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.8, 1.8))
    field = cv2.resize(rng.standard_normal((16, 16)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    bias = rng.uniform(-0.5, 0.8) if flip_bias is None else flip_bias  # how much of the patch is swapped
    alpha = 1.0 / (1.0 + np.exp(-4.0 * (field - bias)))
    f = f * (1 - alpha) + (1 - f) * alpha
    f = np.clip(f, 0, 1) ** rng.uniform(0.6, 1.6)
    return np.clip(f * 255, 0, 255).astype(np.uint8)


def camera_effects(img16: np.ndarray, rng, vignette: float = 0.25, noise: float = 30.0) -> np.ndarray:
    """Lens shading (darker towards the edges, random strength/centre) + sensor noise on a 16-bit frame."""
    h, w = img16.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2 + rng.normal(0, w * 0.05), h / 2 + rng.normal(0, h * 0.05)
    r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (w * w / 4 + h * h / 4)
    shade = 1 - rng.uniform(0.3, 1.0) * vignette * r2
    out = img16.astype(np.float32)
    valid = out > 0
    base = np.median(out[valid]) if valid.any() else 0
    out = (out - base) * shade + base * shade + rng.normal(0, noise, out.shape)
    out = np.clip(out, 1, 65535).astype(np.uint16)
    out[~valid] = 0
    return out


class Terrain:
    """Height map (metres above a datum) on the same north-up grid convention as TextureMap."""

    def __init__(self, z: np.ndarray, gsd: float):
        self.z = z.astype(np.float32)
        self.gsd = gsd
        self.h, self.w = z.shape

    def height(self, N, E):
        N, E = np.asarray(N, float), np.asarray(E, float)
        col = (E / self.gsd + (self.w - 1) / 2.0).astype(np.float32)
        row = (-N / self.gsd + (self.h - 1) / 2.0).astype(np.float32)
        return cv2.remap(self.z, np.atleast_2d(col), np.atleast_2d(row), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).reshape(N.shape)

    @staticmethod
    def flat(extent_m: float = 1000.0):
        return Terrain(np.zeros((8, 8), np.float32), extent_m / 8)


def make_terrain(extent_m: float = 3000.0, relief_m: float = 60.0, gsd: float = 5.0, seed: int = 0) -> Terrain:
    """Smooth rolling hills: peak-to-trough height range about relief_m over the area."""
    rng = np.random.default_rng(seed)
    n = int(extent_m / gsd)
    z = np.zeros((n, n), np.float32)
    for k, w in [(3, 1.0), (6, 0.5), (12, 0.25)]:
        z += w * cv2.resize(rng.standard_normal((k, k)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    z -= z.min()
    z *= relief_m / max(z.max(), 1e-6)
    return Terrain(z, gsd)


def cast_rays(d_ned: np.ndarray, cam_ne, cam_z: float, terrain: Terrain | None, iters: int = 20):
    """Intersect NED rays from a camera at (cam_ne, height cam_z above datum) with the terrain.

    Returns ground N, E and a hit mask. Fixed-point iteration on the ray parameter; fine for
    gentle terrain (no occlusion handling).
    """
    down = d_ned[..., 2]
    hit = down > np.cos(np.radians(85)) * np.linalg.norm(d_ned, axis=-1)
    safe = np.where(hit, down, 1.0)
    z = 0.0 if terrain is None else float(np.median(terrain.z))
    t = (cam_z - z) / safe
    for _ in range(iters if terrain is not None else 0):
        N = d_ned[..., 0] * t + cam_ne[0]
        E = d_ned[..., 1] * t + cam_ne[1]
        t_new = (cam_z - terrain.height(N, E)) / safe
        t = 0.3 * t + 0.7 * t_new
    hit &= t > 0
    return d_ned[..., 0] * t + cam_ne[0], d_ned[..., 1] * t + cam_ne[1], hit


def render_view(tmap: TextureMap, cam: Camera, R_nc: np.ndarray, cam_z: float, uav_ne,
                terrain: Terrain | None = None, supersample: int = 2, noise: float = 2.0,
                blur: float = 0.5, rng=None, to_uint16: bool = True):
    """Render what `cam` sees from height cam_z (above the terrain datum; above flat ground if
    terrain is None) over ground point uav_ne. Returns (img, valid)."""
    rng = rng or np.random.default_rng()
    hc = cam.scaled(supersample)
    cols, rows = np.meshgrid(np.arange(hc.width, dtype=float), np.arange(hc.height, dtype=float))
    d = hc.unproject(np.stack([cols, rows], -1)) @ R_nc.T
    N, E, hit = cast_rays(d, uav_ne, cam_z, terrain)
    agl = cam_z - (0.0 if terrain is None else float(terrain.height(uav_ne[0], uav_ne[1])))
    img, valid = tmap._lookup(N, E, max(agl, 1.0) / hc.fx)
    img = img.astype(np.float32)
    img[~(hit & valid)] = 0
    img = cv2.resize(img, (cam.width, cam.height), interpolation=cv2.INTER_AREA)
    valid = cv2.resize((hit & valid).astype(np.uint8), (cam.width, cam.height), interpolation=cv2.INTER_NEAREST) > 0
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    gain, offset = rng.uniform(0.8, 1.2), rng.uniform(-15, 15)
    img = img * gain + offset + rng.normal(0, noise, img.shape)
    if to_uint16:  # mimic a 16-bit non-radiometric sensor
        img = np.clip(img * 64 + 8000, 0, 65535).astype(np.uint16)
    else:
        img = np.clip(img, 0, 255).astype(np.uint8)
    img[~valid] = 0
    return img, valid
