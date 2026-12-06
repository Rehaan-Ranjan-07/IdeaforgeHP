"""Provide rotations, camera-mount adapters and the pixel <-> ground mapping over flat ground.

Frames
  NED world : x = North, y = East, z = Down; origin at the camera (lever arm ignored).
  FRD body  : x = Forward, y = Right, z = Down.
  Camera    : x = image right, y = image down, z = optical axis (OpenCV).

Everything downstream needs only R_nc, the rotation taking camera-frame vectors to NED; FixedMountAdapter builds it
from the metadata attitude (yaw, pitch, roll) and the problem-statement mounting R_BC_PS.
"""
from __future__ import annotations

import numpy as np

from high_alt.image_proc.photo.camera import Camera


def rot_zyx(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Return the aerospace ZYX rotation R = Rz(yaw) @ Ry(pitch) @ Rx(roll), which maps body to NED."""
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    return Rz @ Ry @ Rx


# Problem-statement mount: the camera looks down, image right = UAV left (-y_b), image down = UAV front (+x_b).
R_BC_PS = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)


def boresight(rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0) -> np.ndarray:
    """Return a small fixed camera misalignment as rotations about the camera's own x, y and z axes.

    rx: about image-right axis (tilts the view up/down in the image)
    ry: about image-down axis  (tilts the view left/right in the image)
    rz: about the optical axis (rotates the image)
    """
    return rot_zyx(rz_deg, ry_deg, rx_deg)


class FixedMountAdapter:
    """Model a hard-mounted camera: the attitude is the airframe's (FRD -> NED, ZYX); R_bc maps camera to body."""

    def __init__(self, R_bc: np.ndarray, name: str = "fixed"):
        self.R_bc = np.asarray(R_bc, float)
        self.name = name

    def R_nc(self, yaw, pitch, roll, R_bore=None):
        """Return the camera-to-NED rotation, with the optional boresight R_bore applied in the camera frame."""
        R = rot_zyx(yaw, pitch, roll) @ self.R_bc
        return R if R_bore is None else R @ R_bore


def pixel_to_ground(uv, cam: Camera, R_nc: np.ndarray, h_agl: float) -> np.ndarray:
    """Map distorted pixels (n, 2) to ground offsets (n, 2) as [N, E] metres; NaN where the ray misses."""
    rays = cam.unproject(np.asarray(uv, float).reshape(-1, 2))
    d = rays @ R_nc.T  # NED directions
    out = h_agl * d[:, :2] / np.where(d[:, 2:3] > 1e-12, d[:, 2:3], np.nan)
    out[d[:, 2] <= 1e-12] = np.nan
    return out


def ground_to_pixel(ne, cam: Camera, R_nc: np.ndarray, h_agl: float):
    """Map ground offsets (n, 2) [N, E] to distorted pixels (n, 2) and valid (n,) (in front, lens-valid)."""
    ne = np.asarray(ne, float).reshape(-1, 2)
    p_ned = np.column_stack([ne, np.full(len(ne), h_agl)])
    p_cam = p_ned @ R_nc  # == (R_nc.T @ p.T).T
    return cam.project(p_cam)

