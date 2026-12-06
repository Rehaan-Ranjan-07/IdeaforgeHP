"""image_proc 11.0.0: no CLAHE; Wallis is part of the MaDCoW step; fixed order MaDCoW + Wallis -> Restormer (madcow_first)."""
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


def test_version_and_no_contrast_switch():
    assert image_proc.__version__ == "11.0.0"
    assert not hasattr(image_proc, "CONTRAST")         # HIGH_ALT_CONTRAST is gone: nothing can turn CLAHE back on


def _record(monkeypatch, calls):
    real_w = enhance.adaptive_wallis
    monkeypatch.setattr(enhance, "clahe", lambda *a, **k: calls.append("clahe") or (_ for _ in ()).throw(AssertionError("CLAHE ran")))
    monkeypatch.setattr(enhance, "adaptive_wallis", lambda *a, **k: (calls.append("wallis"), real_w(*a, **k))[1])


def test_madcow_alone_runs_wallis_and_no_clahe(monkeypatch):
    calls = []
    _record(monkeypatch, calls)
    out = Preprocessor(("madcow",))(_raw(), dict(CAM, alt=1400.0))
    assert out.dtype == np.uint16 and (out > 0).mean() > 0.9
    assert calls == ["wallis"]


@pytest.mark.parametrize("alt,mode,order", [(150.0, None, ["wallis", "restore"]),          # default at any altitude:
                                            (1400.0, None, ["wallis", "restore"]),         # MaDCoW + Wallis -> Restormer
                                            (1400.0, "restormer_first", ["restore", "wallis"])])   # Restormer -> MaDCoW + Wallis
def test_step_order_without_clahe(monkeypatch, alt, mode, order):
    calls = []
    _record(monkeypatch, calls)
    pp = Preprocessor(("restormer", "madcow"), weights_dir=WEIGHTS, **({"order": mode} if mode else {}))
    real_r = pp.prep.restore
    monkeypatch.setattr(pp.prep, "restore", lambda *a, **k: (calls.append("restore"), real_r(*a, **k))[1])
    out = pp(_raw(), dict(CAM, alt=alt))
    assert out.dtype == np.uint16 and (out > 0).mean() > 0.9
    assert calls == order
