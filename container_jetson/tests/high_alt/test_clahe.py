"""CLAHE (image_proc 10.0.0): ON by default at every altitude; Wallis always runs first and CLAHE is applied to its output."""
from pathlib import Path

import numpy as np
import pytest

from high_alt import image_proc
from high_alt.image_proc import Preprocessor
from high_alt.image_proc.tirpp import enhance

WEIGHTS = Path(__file__).resolve().parents[2] / "models" / "high_alt" / "weights"   # read only
CAM = dict(cam_fx=202.4, cam_fy=202.3, cam_cx=163.5, cam_cy=121.7, cam_k1=-0.2776, cam_k2=0.0649, cam_k3=0.0, cam_p1=0.00086, cam_p2=-0.00014)


def _raw():
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:256, 0:320]
    return (20700 + 300 * np.sin(xx / 17.0) * np.cos(yy / 23.0) + rng.normal(0, 15, (256, 320))).astype(np.uint16)


def test_clahe_is_the_default_contrast_step():
    assert image_proc.__version__ == "10.0.0"
    assert image_proc.CONTRAST == "clahe"            # unless the environment sets HIGH_ALT_CONTRAST=wallis for this run


def test_clahe_with_valid_mask_fills_with_the_nearest_value_and_zeroes_outside():
    rng = np.random.default_rng(0)
    x = rng.random((64, 80)).astype(np.float32)
    valid = np.zeros(x.shape, bool)
    valid[8:56, 10:70] = True
    x[~valid] = 0
    out, _ = enhance.clahe(x, valid)
    assert out.shape == x.shape and out.dtype == np.float32
    assert (out[~valid] == 0).all() and out[valid].min() >= 0 and out[valid].max() <= 1
    flat, _ = enhance.clahe(x)                         # no mask: unchanged behaviour
    assert flat.shape == x.shape


@pytest.mark.parametrize("contrast,order", [("clahe", ["wallis", "clahe"]), ("wallis", ["wallis"])])
def test_wallis_always_runs_and_clahe_follows_it(monkeypatch, contrast, order):
    calls = []
    real_c, real_w = enhance.clahe, enhance.adaptive_wallis
    monkeypatch.setattr(image_proc, "CONTRAST", contrast)
    monkeypatch.setattr(enhance, "clahe", lambda *a, **k: (calls.append("clahe"), real_c(*a, **k))[1])
    monkeypatch.setattr(enhance, "adaptive_wallis", lambda *a, **k: (calls.append("wallis"), real_w(*a, **k))[1])
    out = Preprocessor(("madcow",))(_raw(), dict(CAM, alt=1400.0))
    assert out.dtype == np.uint16 and (out > 0).mean() > 0.9
    assert calls == order


def test_clahe_changes_the_frame_without_changing_the_valid_area(monkeypatch):
    raw, meta = _raw(), dict(CAM, alt=1400.0)
    monkeypatch.setattr(image_proc, "CONTRAST", "clahe")
    on = Preprocessor(("madcow",))(raw, meta)
    monkeypatch.setattr(image_proc, "CONTRAST", "wallis")
    off = Preprocessor(("madcow",))(raw, meta)
    assert ((on > 0) == (off > 0)).all()
    assert np.abs(on.astype(float) - off.astype(float)).mean() > 100            # Wallis then CLAHE is not Wallis alone


@pytest.mark.parametrize("alt", [150.0, 1400.0])    # alt < 500 m: Restormer first; >= 500 m: MaDCoW first
def test_clahe_runs_in_both_altitude_orders(monkeypatch, alt):
    raw, meta = _raw(), dict(CAM, alt=alt)
    monkeypatch.setattr(image_proc, "CONTRAST", "clahe")
    on = Preprocessor(("restormer", "madcow"), weights_dir=WEIGHTS)(raw, meta)
    monkeypatch.setattr(image_proc, "CONTRAST", "wallis")
    off = Preprocessor(("restormer", "madcow"), weights_dir=WEIGHTS)(raw, meta)
    assert on.dtype == np.uint16 and (on > 0).mean() > 0.9
    assert ((on > 0) == (off > 0)).all()
    assert np.abs(on.astype(float) - off.astype(float)).mean() > 100


@pytest.mark.parametrize("alt,order", [(150.0, ["restore", "wallis", "clahe"]),     # Restormer -> MaDCoW + Wallis -> CLAHE
                                       (1400.0, ["wallis", "restore", "clahe"])])   # MaDCoW + Wallis -> Restormer -> CLAHE
def test_wallis_is_part_of_madcow_and_clahe_is_last_in_both_orders(monkeypatch, alt, order):
    calls = []
    real_c, real_w = enhance.clahe, enhance.adaptive_wallis
    monkeypatch.setattr(image_proc, "CONTRAST", "clahe")
    monkeypatch.setattr(enhance, "clahe", lambda *a, **k: (calls.append("clahe"), real_c(*a, **k))[1])
    monkeypatch.setattr(enhance, "adaptive_wallis", lambda *a, **k: (calls.append("wallis"), real_w(*a, **k))[1])
    pp = Preprocessor(("restormer", "madcow"), weights_dir=WEIGHTS)
    real_r = pp.prep.restore
    monkeypatch.setattr(pp.prep, "restore", lambda *a, **k: (calls.append("restore"), real_r(*a, **k))[1])
    out = pp(_raw(), dict(CAM, alt=alt))
    assert out.dtype == np.uint16 and (out > 0).mean() > 0.9
    assert calls == order
