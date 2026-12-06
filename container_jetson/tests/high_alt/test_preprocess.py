"""Pre-processing: step parsing, DEM gate weights, Restormer + MaDCoW on a synthetic frame."""
from pathlib import Path

import numpy as np
import pytest

from high_alt.map_prep.dem_gate import RampDemGate
from high_alt.image_proc import DEFAULT_STEPS, Preprocessor, parse_steps

WEIGHTS = Path(__file__).resolve().parents[2] / "models" / "high_alt" / "weights"   # read only


def test_parse_steps():
    assert parse_steps("none") == () and parse_steps("") == ()
    assert parse_steps(DEFAULT_STEPS) == ("restormer", "madcow", "demgate")
    with pytest.raises(ValueError):
        parse_steps("restormer,blur")


def test_gate_weights():
    g = RampDemGate(dem_type="dsm", h_off=400.0, h_full=800.0)       # e = 6 m
    assert g.weight(300.0, 0.0) == 0.0                              # low and flat: DEM not used
    assert g.weight(600.0, 0.0) == pytest.approx(0.5)               # linear ramp 400 -> 800
    assert g.weight(900.0, 0.0) == 1.0                              # high: full DEM
    assert g.weight(300.0, 30.0) == 1.0                             # terrain override (|dz| >= 4e = 24 m)
    assert g.weight(300.0, 18.0) == pytest.approx(0.5)              # 2e = 12 m .. 4e = 24 m


def test_height_matches_original_when_full_weight():
    g = RampDemGate(dem_type="dsm", h_off=400.0, h_full=800.0)
    alt, dz = 1000.0, 7.0
    assert alt - g.weight(alt, dz) * dz == alt - dz                 # original rule: alt + takeoff - z = alt - dz


def test_restormer_madcow_on_synthetic_frame():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:256, 0:320]
    base = 20700 + 300 * np.sin(xx / 17.0) * np.cos(yy / 23.0) + 200 * (rng.random((256, 320)) > 0.995)
    raw = (base + rng.normal(0, 15, base.shape)).astype(np.uint16)
    meta = dict(cam_fx=202.4, cam_fy=202.3, cam_cx=163.5, cam_cy=121.7, cam_k1=-0.2776, cam_k2=0.0649, cam_k3=0.0, cam_p1=0.00086, cam_p2=-0.00014)
    out = Preprocessor(("restormer", "madcow"), weights_dir=WEIGHTS)(raw, meta)
    assert out.shape == raw.shape and out.dtype == np.uint16
    assert (out > 0).mean() > 0.9                                   # ~98 % of the sensor grid is valid on real frames
    only_restormer = Preprocessor(("restormer",), weights_dir=WEIGHTS)(raw, meta)
    assert only_restormer.shape == raw.shape and float(only_restormer.min()) >= 1.0 - 1e-3


def test_preprocessor_madcow_implementation_switch(monkeypatch):
    """$HIGH_ALT_MADCOW selects madcow_np (default) or madcow.py (7.0.0); anything else fails when building."""
    monkeypatch.delenv("HIGH_ALT_MADCOW", raising=False)
    assert Preprocessor(("madcow",)).madcow_impl == "numpy"
    monkeypatch.setenv("HIGH_ALT_MADCOW", "torch")
    assert Preprocessor(("madcow",)).madcow_impl == "torch"
    monkeypatch.setenv("HIGH_ALT_MADCOW", "jax")
    with pytest.raises(ValueError):
        Preprocessor(("madcow",))


def _synth_raw():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:256, 0:320]
    base = 20700 + 300 * np.sin(xx / 17.0) * np.cos(yy / 23.0) + 200 * (rng.random((256, 320)) > 0.995)
    return (base + rng.normal(0, 15, base.shape)).astype(np.uint16)


def test_fixed_order_madcow_first():
    """10.2.0: MaDCoW -> Restormer for every frame, whatever its altitude (no 500 m switch); restormer_first still selectable."""
    raw = _synth_raw()
    cam = dict(cam_fx=202.4, cam_fy=202.3, cam_cx=163.5, cam_cy=121.7, cam_k1=-0.2776, cam_k2=0.0649, cam_k3=0.0, cam_p1=0.00086, cam_p2=-0.00014)
    pre = Preprocessor(("restormer", "madcow"), weights_dir=WEIGHTS)
    assert pre.order == "madcow_first"
    assert all(pre._high(m) for m in (dict(cam, alt=150.0), dict(cam, alt=300.0), dict(cam, alt=1000.0), cam))
    rf = Preprocessor(("restormer", "madcow"), weights_dir=WEIGHTS, order="restormer_first")
    assert not any(rf._high(m) for m in (dict(cam, alt=300.0), dict(cam, alt=1000.0)))
    assert not Preprocessor(("madcow",))._high(dict(cam, alt=1000.0))      # no Restormer: MaDCoW alone
    with pytest.raises(ValueError):
        Preprocessor(("madcow",), order="auto")
    high = pre(raw, dict(cam, alt=300.0))
    assert high.shape == raw.shape and high.dtype == np.uint16 and (high > 0).mean() > 0.9
    assert np.array_equal(high, pre(raw, cam))                      # a frame without alt takes the same order
    assert not np.array_equal(high, rf(raw, dict(cam, alt=300.0)))
