"""Ported to high_alt 7.0.0: imports only (ppt.search.locate -> high_alt.runner.locate)."""
import numpy as np
import pytest

from high_alt.runner.locate import HEIGHT_TEMPS_C, height_factor


def test_height_factor_is_one_at_standard_atmosphere():
    assert height_factor(15.0, 0.0) == pytest.approx(1.0)
    assert height_factor(15.0 - 0.0065 * 300, 300.0) == pytest.approx(1.0)   # ISA temperature at a 300 m take-off


def test_height_factor_grows_with_temperature():
    f = [height_factor(t, 250.0) for t in HEIGHT_TEMPS_C]
    assert HEIGHT_TEMPS_C == (10.0, 20.0, 30.0, 40.0, 50.0)
    assert np.all(np.diff(f) > 0)
    assert f[0] == pytest.approx(283.15 / (288.15 - 0.0065 * 250))
