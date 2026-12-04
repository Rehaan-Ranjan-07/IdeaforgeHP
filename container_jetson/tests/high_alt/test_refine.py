"""Ported to high_alt 7.0.0: imports only (ppt.photo -> high_alt.image_proc.photo)."""
import numpy as np
import pytest

from high_alt.image_proc.photo.camera import Camera
from high_alt.image_proc.photo.geometry import FixedMountAdapter, R_BC_PS, boresight, pixel_to_ground
from high_alt.image_proc.photo.refine import refine_pose
from _synth import ps_camera_guess

VPAIR_LIKE = Camera(800, 600, 750.0, 750.0, 399.5, 299.5, (), "pinhole")


@pytest.mark.parametrize("cam,h", [(ps_camera_guess(), 300.0), (VPAIR_LIKE, 320.0)])
def test_refine_recovers_position_from_wrong_tilt(cam, h):
    rng = np.random.default_rng(0)
    ad = FixedMountAdapter(R_BC_PS)
    att_true = (40.0, 6.0, -9.0)
    R_true = ad.R_nc(*att_true)
    cam_ne = np.array([12.0, -7.0])
    uv = rng.uniform([0, 0], [cam.width - 1, cam.height - 1], (400, 2))
    g = pixel_to_ground(uv, cam, R_true, h) + cam_ne          # where those pixels really look
    uv_obs = uv + rng.normal(0, 0.7, uv.shape)               # matching noise
    att_rep = (att_true[0] + 1.0, att_true[1] + 2.0, att_true[2] - 2.0)  # readings 2 deg off
    R_rep = ad.R_nc(*att_rep)
    # naive answer (trust readings): error ~ h * tan(2 deg) ~ 10 m
    res = refine_pose(uv_obs, g, cam, R_rep, cam_ne + np.array([8.0, -6.0]), h * 1.05, prior_deg=3.0)
    err = np.hypot(*(res["ne"] - cam_ne))
    assert err < 1.5, (err, res)


def test_refine_too_few_points():
    assert refine_pose(np.zeros((5, 2)), np.zeros((5, 2)), VPAIR_LIKE, np.eye(3), (0, 0), 100.0) is None
