"""Opt-in barometric allowance of the coarse height bands (--coarse-temp-max / --coarse-centre-temp): off = unchanged.

Ported to high_alt 7.0.0: imports only (ppt.search -> high_alt.runner).
"""
import numpy as np

from high_alt.runner.area import band_fit, scale_bands
from high_alt.runner.locate import height_factor


def _old_scale_bands(h, tol, unc, max_bands=6, h_ref=None):          # the code before the options, verbatim
    lh = np.log(np.asarray(h, float))
    lh = lh[np.isfinite(lh)]
    c0 = np.log(h_ref) if h_ref else float(np.median(lh))
    k0 = int(np.floor((lh.min() - unc - tol - c0) / (2 * tol)))
    k1 = int(np.ceil((lh.max() + unc + tol - c0) / (2 * tol)))
    centres = c0 + 2 * tol * np.arange(k0, k1 + 1)
    need = np.array([(np.abs(lh - c) <= unc + tol + 1e-9).sum() for c in centres])
    keep = [i for i in np.argsort(-need, kind="stable")[:max_bands] if need[i] >= max(1, 0.01 * lh.size)]
    return np.exp(centres[keep])


def test_options_off_are_bit_identical():
    rng = np.random.default_rng(0)
    h = rng.uniform(500, 1800, 4000)
    for tol, unc in [(0.012, 0.02), (0.03, 0.04), (0.05, 0.06)]:
        assert np.array_equal(scale_bands(h, tol, unc, 4, 1000.0), _old_scale_bands(h, tol, unc, 4, 1000.0))
        assert np.array_equal(scale_bands(h, tol, unc, 4, 1000.0, up=0.0), _old_scale_bands(h, tol, unc, 4, 1000.0))
    lh = np.log(rng.uniform(300, 2500, 5000))
    for hb in (400.0, 900.0, 1700.0):
        assert np.array_equal(band_fit(lh, hb, 0.02, 0.012), np.abs(lh - np.log(hb)) <= 0.02 + 0.012 + 1e-9)


def test_temp_max_30_accepts_a_band_5_percent_above():
    h, tol, unc = 1000.0, 0.012, 0.02                      # allowance today: +-3.2 %
    up = float(np.log(height_factor(30.0, 191.0)))          # +5.5 %
    lh = np.log(np.array([h]))
    assert not band_fit(lh, h * 1.05, unc, tol)[0]          # rejected today
    assert band_fit(lh, h * 1.05, unc, tol, up=up)[0]       # accepted with --coarse-temp-max 30
    assert band_fit(lh, h * 0.97, unc, tol, up=up)[0]       # the lower side is unchanged
    assert not band_fit(lh, h * 0.95, unc, tol, up=up)[0]


def test_centre_temp_moves_the_band_range():
    h, tol, unc = 1000.0, 0.012, 0.02
    sh = float(np.log(height_factor(20.0, 191.0)))          # +2.2 %
    lh = np.log(np.array([h]))
    assert not band_fit(lh, h * 1.05, unc, tol)[0] and band_fit(lh, h * 1.05, unc, tol, shift=sh)[0]
    assert band_fit(lh, h * 1.0, unc, tol, shift=sh)[0] and not band_fit(lh, h * 0.96, unc, tol, shift=sh)[0]


def test_scale_bands_covers_the_upper_range_and_reports_wanted():
    h = np.full(500, 1000.0)
    info = {}
    b0 = scale_bands(h, 0.012, 0.02, 4, 1000.0)
    b1 = scale_bands(h, 0.012, 0.02, 4, 1000.0, up=float(np.log(1.0566)), info=info)
    assert b1.max() > b0.max() and b1.min() >= b0.min() * 0.97   # a higher band is wanted
    assert info["bands_wanted"] >= len(b1)


def test_default_is_25_c_and_none_switches_it_off():
    import inspect
    from high_alt.runner.locate import Locator
    assert inspect.signature(Locator.__init__).parameters["coarse_temp_max"].default == 25.0
    up = float(np.log(height_factor(25.0, 191.0)))                     # +3.8 % (take-off 191 m)
    lh = np.log(np.array([1000.0]))
    assert band_fit(lh, 1000.0 * 1.06, 0.02, 0.01, up=up)[0] and not band_fit(lh, 1000.0 * 1.08, 0.02, 0.01, up=up)[0]
