"""M2: camera attitude from the metadata, and the tilt nadir.py needs.

Conventions (HP3 problem statement; also used by research/orthorectification/ortho_uav.py):
  * world frame NED (x north, y east, z down)
  * body attitude ZYX: R_nb = Rz(yaw) Ry(pitch) Rx(roll)
  * camera hard-mounted looking down, rotated Rz(-90 deg) about its axis
    (image right = UAV left, image down = UAV front)
  * camera frame OpenCV (x right, y down, z along the optical axis)
  * angles may be 0-360 (pitch 352 = -8); cos/sin handle that
"""
import math

import numpy as np


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def cam_to_ned(yaw, pitch, roll):
    """Rotation taking camera-frame directions to NED."""
    y, p, r = map(math.radians, (yaw, pitch, roll))
    return _rz(y) @ _ry(p) @ _rx(r) @ _rz(-math.pi / 2)


def tilt_from_attitude(R_nc):
    """(tilt_deg, tilt_dir_deg, n_c) for nadir.py.

    n_c is "straight down" seen from the camera. tilt = angle between it and the
    optical axis; tilt_dir = its direction in the image. With these, nadir.py's
    rotation (axis (sin d, -cos d, 0), angle tilt) turns n_c exactly onto the new
    optical axis: the rotation axis must be n_c x z = (n_y, -n_x, 0), so
    d = atan2(n_y, n_x).
    """
    n = R_nc.T @ np.array([0.0, 0.0, 1.0])
    tilt = math.degrees(math.acos(np.clip(n[2], -1, 1)))
    tilt_dir = math.degrees(math.atan2(n[1], n[0])) % 360.0
    return tilt, tilt_dir, n
