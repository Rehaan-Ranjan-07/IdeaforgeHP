"""Serve start-up uses the preprocessing output only: map artefacts present -> loaded at once; missing or for another map -> RuntimeError,
nothing built (GEOLOC_PREP_AT_SERVE=1 restores the build into scratch, tests only)."""
import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from high_alt.map_prep import cache, prepare  # noqa: E402


def _write(path, seed):
    from rasterio.transform import from_origin
    img = np.random.default_rng(seed).integers(1, 2048, (600, 700), dtype=np.uint16)
    with rasterio.open(path, "w", driver="GTiff", width=img.shape[1], height=img.shape[0], count=1, dtype="uint16",
                       crs="EPSG:32643", transform=from_origin(300000.0, 2120000.0, 0.56, 0.56), nodata=0) as d:
        d.write(img, 1)


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.delenv("GEOLOC_PREP_AT_SERVE", raising=False)
    m, pre, scr = tmp_path / "map", tmp_path / "pre", tmp_path / "scratch"
    m.mkdir()
    pre.mkdir()
    _write(m / "scene.tif", 0)
    yield m, pre, scr
    cache.set_cache_root(None)


def test_missing_artefacts_stop_and_build_nothing(dirs):
    m, pre, scr = dirs
    with pytest.raises(RuntimeError, match="Serve does not build"):
        prepare.ensure_prepared(str(m), str(pre), str(scr), log=lambda *_: None, check_hashes=True)
    assert not scr.exists() and not (pre / prepare.SUBDIR).exists()


def test_present_artefacts_are_used_directly(dirs):
    m, pre, scr = dirs
    prepare.run(str(m), str(pre), log=lambda *_: None)
    res = prepare.ensure_prepared(str(m), str(pre), str(scr), log=lambda *_: None, check_hashes=True)
    assert res["cache_root"].startswith(str(pre)) and len(res["maps"]) == 1 and not scr.exists()


def test_artefacts_of_another_map_stop(dirs):
    m, pre, scr = dirs
    prepare.run(str(m), str(pre), log=lambda *_: None)
    _write(m / "second.tif", 1)                                        # the map folder changed after preprocessing
    with pytest.raises(RuntimeError, match="prepared for other map files"):
        prepare.ensure_prepared(str(m), str(pre), str(scr), log=lambda *_: None)
    assert not scr.exists()


def test_build_at_serve_only_when_asked(dirs, monkeypatch):
    m, pre, scr = dirs
    monkeypatch.setenv("GEOLOC_PREP_AT_SERVE", "1")
    res = prepare.ensure_prepared(str(m), str(pre), str(scr), log=lambda *_: None)
    assert res["cache_root"].startswith(str(scr))
