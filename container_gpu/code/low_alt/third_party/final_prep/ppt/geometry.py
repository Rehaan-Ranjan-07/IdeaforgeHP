"""Rotations, camera-mount adapters and pixel <-> ground mapping (flat ground).

Frames
  NED world : x = North, y = East, z = Down; origin at the camera (lever arm ignored).
  FRD body  : x = Forward, y = Right, z = Down.
  Camera    : x = image right, y = image down, z = optical axis (OpenCV).

Everything downstream only needs R_nc, the rotation taking camera-frame vectors to NED.
Each data source has a small adapter that builds R_nc from its own metadata.
"""
from __future__ import annotations

import numpy as np

from .camera import Camera


def rot_zyx(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Aerospace ZYX: R = Rz(yaw) @ Ry(pitch) @ Rx(roll). Maps body -> NED."""
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    return Rz @ Ry @ Rx


# PS mount: camera looks down, image right = UAV left (-y_b), image down = UAV front (+x_b).
R_BC_PS = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
# DJI gimbal at (0,0,0): optical axis forward (+x), image right = right (+y), image down = down (+z).
R_GC_DJI = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)


def boresight(rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0) -> np.ndarray:
    """Small fixed camera misalignment, as rotations about the camera's own x, y, z axes.

    rx: about image-right axis (tilts the view up/down in the image)
    ry: about image-down axis  (tilts the view left/right in the image)
    rz: about the optical axis (rotates the image)
    """
    return rot_zyx(rz_deg, ry_deg, rx_deg)


def R_nc_from_ps(yaw, pitch, roll, R_bore=None) -> np.ndarray:
    R = rot_zyx(yaw, pitch, roll) @ R_BC_PS
    return R if R_bore is None else R @ R_bore


def R_nc_from_dji_gimbal(g_yaw, g_pitch, g_roll, R_bore=None) -> np.ndarray:
    R = rot_zyx(g_yaw, g_pitch, g_roll) @ R_GC_DJI
    return R if R_bore is None else R @ R_bore


class PSAdapter:
    """Problem-statement camera: hard-mounted nadir, attitude is the airframe's (FRD -> NED)."""
    name = "ps"

    @staticmethod
    def R_nc(yaw, pitch, roll, R_bore=None):
        return R_nc_from_ps(yaw, pitch, roll, R_bore)

    @staticmethod
    def nadir_attitude(yaw, pitch, roll):
        """Attitude used by the naive baseline: keep heading, assume the camera looks straight down."""
        return yaw, 0.0, 0.0


class DJIGimbalAdapter:
    """DJI gimbal camera: angles are the gimbal's; pitch -90 = nadir."""
    name = "dji"

    @staticmethod
    def R_nc(yaw, pitch, roll, R_bore=None):
        return R_nc_from_dji_gimbal(yaw, pitch, roll, R_bore)

    @staticmethod
    def nadir_attitude(yaw, pitch, roll):
        return yaw, -90.0, 0.0


class FixedMountAdapter:
    """Any hard-mounted camera: attitude is the airframe's (FRD -> NED, ZYX), R_bc maps camera -> body.

    PSAdapter is the special case R_bc = R_BC_PS. Used for VPAIR, whose calibration file gives the
    camera-to-IMU rotation directly.
    """

    def __init__(self, R_bc: np.ndarray, name: str = "fixed"):
        self.R_bc = np.asarray(R_bc, float)
        self.name = name

    def R_nc(self, yaw, pitch, roll, R_bore=None):
        R = rot_zyx(yaw, pitch, roll) @ self.R_bc
        return R if R_bore is None else R @ R_bore

    @staticmethod
    def nadir_attitude(yaw, pitch, roll):
        return yaw, 0.0, 0.0


ADAPTERS = {"ps": PSAdapter, "dji": DJIGimbalAdapter}


# ----------------------------------------------------------------------------- homographies
def ground_homography(K: np.ndarray, R_nc: np.ndarray, h_agl: float) -> np.ndarray:
    """Undistorted pixel (u, v, 1) -> homogeneous (N, E, 1), metres from the point below the UAV."""
    return np.diag([h_agl, h_agl, 1.0]) @ R_nc @ np.linalg.inv(K)


def ortho_matrix(gsd: float, col0: float, row0: float) -> np.ndarray:
    """(N, E, 1) -> output pixel (col, row, 1). North-up; (col0, row0) is where N = E = 0 lands."""
    return np.array([[0, 1 / gsd, col0], [-1 / gsd, 0, row0], [0, 0, 1]], float)


def ortho_matrix_centered(gsd: float, out_w: int, out_h: int) -> np.ndarray:
    return ortho_matrix(gsd, (out_w - 1) / 2.0, (out_h - 1) / 2.0)


# ----------------------------------------------------------------------------- point mapping
def pixel_to_ground(uv, cam: Camera, R_nc: np.ndarray, h_agl: float) -> np.ndarray:
    """Distorted pixels (n, 2) -> ground offsets (n, 2) as [N, E] metres; NaN where the ray misses."""
    rays = cam.unproject(np.asarray(uv, float).reshape(-1, 2))
    d = rays @ R_nc.T  # NED directions
    out = h_agl * d[:, :2] / np.where(d[:, 2:3] > 1e-12, d[:, 2:3], np.nan)
    out[d[:, 2] <= 1e-12] = np.nan
    return out


def ground_to_pixel(ne, cam: Camera, R_nc: np.ndarray, h_agl: float):
    """Ground offsets (n, 2) [N, E] -> distorted pixels (n, 2), valid (n,) (in front & lens-valid)."""
    ne = np.asarray(ne, float).reshape(-1, 2)
    p_ned = np.column_stack([ne, np.full(len(ne), h_agl)])
    p_cam = p_ned @ R_nc  # == (R_nc.T @ p.T).T
    return cam.project(p_cam)


def nadir_pixel(cam: Camera, R_nc: np.ndarray):
    """Pixel that sees the point directly below the camera (may lie outside the image)."""
    uv, ok = cam.project((np.array([0.0, 0.0, 1.0]) @ R_nc)[None])
    return uv[0], bool(ok[0])


def off_nadir_deg(R_nc: np.ndarray) -> float:
    """Angle between the optical axis and straight down."""
    return float(np.degrees(np.arccos(np.clip(R_nc[2, 2], -1, 1))))
