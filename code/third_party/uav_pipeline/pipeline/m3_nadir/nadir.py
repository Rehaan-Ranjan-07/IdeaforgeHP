"""Convert a single raw (tilted) image to nadir and crop it.

Pipeline: undo radial lens distortion -> rotate the camera by the tilt so it looks
straight down (pure-rotation homography K R K^-1) -> scale so the frame centre keeps
1 output px per raw px -> centre and crop to a size x size tile.

Lens (k1, k2, centre) and focal length f come from the JSON written by fit_transform.py.

Usage: python -I nadir.py <raw.png> <out.png> --calib out.json --panel 0
       python -I nadir.py <raw.png> <out.png> --calib out.json --tilt 18.3 --tilt-dir 90
"""
import argparse
import json

import cv2
import numpy as np

CALIB_W = 320  # raw width the calibration was fitted at

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("out")
ap.add_argument("--calib", required=True, help="JSON from fit_transform.py")
ap.add_argument("--panel", type=int, default=None, help="take tilt and direction from this panel record")
ap.add_argument("--tilt", type=float, default=None, help="tilt in degrees (overrides panel)")
ap.add_argument("--tilt-dir", type=float, default=None, help="tilt direction in degrees (overrides panel)")
ap.add_argument("--size", type=int, default=None, help="output tile size (default: max image side)")
args = ap.parse_args()

img = cv2.imread(args.image, cv2.IMREAD_UNCHANGED)
if img is None:
    raise SystemExit(f"could not read {args.image}")
H_IMG, W_IMG = img.shape[:2]

with open(args.calib) as fh:
    calib = json.load(fh)

panel = None
if args.panel is not None:
    panel = calib["panels"][args.panel]
elif len(calib["panels"]) == 1:
    panel = calib["panels"][0]
tilt = args.tilt if args.tilt is not None else (panel["tilt"] if panel else None)
tilt_dir = args.tilt_dir if args.tilt_dir is not None else (panel["tilt_dir_deg"] if panel else None)
if tilt is None or tilt_dir is None:
    raise SystemExit("give --panel, or both --tilt and --tilt-dir")
if not np.isfinite(calib["f"]):
    raise SystemExit("calibration has no focal length (fit needs a tilted panel)")

# Calibration is in pixels at CALIB_W wide; rescale to this image. k1, k2 are relative to R.
sc = W_IMG / CALIB_W
k1, k2 = calib["k1"], calib["k2"]
center = np.array(calib["center"]) * sc
R = calib["R"] * sc
f = calib["f"] * sc


def undistort(points):
    d = (points - center) / R
    r2 = (d * d).sum(axis=1, keepdims=True)
    return center + (points - center) * (1 + k1 * r2 + k2 * r2 * r2)


def distort(points):
    """Inverse of undistort(), via a lookup table on the monotonic radial map."""
    r_d = np.linspace(0, 2.0, 4001)
    r_u = r_d * (1 + k1 * r_d**2 + k2 * r_d**4)
    d = (points - center) / R
    ru = np.hypot(*d.T)
    rd = np.interp(ru, r_u, r_d)
    scale = np.divide(rd, ru, out=np.ones_like(ru), where=ru > 1e-9)
    return center + (points - center) * scale[:, None]


def apply(H, points):
    p = np.c_[points, np.ones(len(points))] @ H.T
    return p[:, :2] / p[:, 2:]


# Nadir homography: rotate by `tilt` about an in-plane axis perpendicular to the tilt direction.
# Axis convention matches the fit, where the perspective row of H is (-ay, ax) * tan(tilt) / f.
phi = np.radians(tilt_dir)
ax, ay = np.sin(phi), -np.cos(phi)
th = np.radians(tilt)
Kx = np.array([[0, 0, ay], [0, 0, -ax], [-ay, ax, 0]])
Rot = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)
K = np.diag([f, f, 1.0])
T = np.array([[1, 0, center[0]], [0, 1, center[1]], [0, 0, 1.0]])
H = T @ K @ Rot @ np.linalg.inv(K) @ np.linalg.inv(T)

# Fixed scale: frame centre keeps 1 output px per raw px, and sits in the middle of the tile.
size = args.size or max(H_IMG, W_IMG)
c_out = apply(H, undistort(center[None]))[0]
probe = apply(H, undistort(center[None] + [[1.0, 0.0], [0.0, 1.0]]))
s = float(np.sqrt(abs(np.linalg.det(np.stack([probe[0] - c_out, probe[1] - c_out])))))
half = (size - 1) / 2
S = np.array([[1 / s, 0, half - c_out[0] / s], [0, 1 / s, half - c_out[1] / s], [0, 0, 1]])

qy, qx = np.mgrid[:size, :size].astype(np.float64)
q = np.stack([qx.ravel(), qy.ravel()], axis=1)
src = distort(apply(np.linalg.inv(S @ H), q))
mx = src[:, 0].reshape(size, size).astype(np.float32)
my = src[:, 1].reshape(size, size).astype(np.float32)
tile = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderValue=0)
valid = (mx >= 0) & (mx <= W_IMG - 1) & (my >= 0) & (my <= H_IMG - 1)
tile[~valid] = 0

cv2.imwrite(args.out, tile)
print(f"tilt {tilt:.1f} deg, dir {tilt_dir:.1f} deg, f={f:.0f} px -> nadir tile {size}x{size}, "
      f"valid area {valid.mean() * 100:.1f}%")
