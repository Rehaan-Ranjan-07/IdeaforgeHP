"""Map artefact names: same-named map files in different sub-folders (Pokhran: 7 folders, each with BAND.tif) get their own
base copy and cache, and serve finds them through the manifest; a flat folder keeps the plain file-stem names."""
import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from high_alt.map_prep import cache, prepare  # noqa: E402

SCENES = ("268234931", "268234941", "268234951")
QUIET = dict(log=lambda *_: None)


def _write(path, seed, res):
    from rasterio.transform import from_origin
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.random.default_rng(seed).integers(1, 2048, (600, 700), dtype=np.uint16)
    with rasterio.open(path, "w", driver="GTiff", width=img.shape[1], height=img.shape[0], count=1, dtype="uint16",
                       crs="EPSG:32643", transform=from_origin(300000.0 + 400 * seed, 2120000.0, res, res), nodata=0) as d:
        d.write(img, 1)
    return img


def _read(path):
    with rasterio.open(path) as d:
        return d.read(1)


@pytest.fixture(autouse=True)
def _no_root(monkeypatch):
    monkeypatch.delenv("GEOLOC_PREP_AT_SERVE", raising=False)
    yield
    cache.set_cache_root(None)


@pytest.mark.parametrize("res", [0.28, 0.56])          # 0.28 m: base copy x2 (the final map); 0.56 m: used as it is
def test_same_file_name_in_subfolders(tmp_path, res):
    m, pre, scr = tmp_path / "map", tmp_path / "pre", tmp_path / "scratch"
    imgs = {s: _write(m / s / "BAND.tif", i, res) for i, s in enumerate(SCENES)}
    man = prepare.run(str(m), str(pre), **QUIET)
    assert [s["path"] for s in man["sources"]] == [f"{s}/BAND.tif" for s in SCENES]   # scene order: sorted by path
    root = pre / prepare.SUBDIR
    names = [f"{s}__BAND" + (".base" if res < 0.5 else "") for s in SCENES]
    if res < 0.5:
        assert [x["path"] for x in man["maps"]] == [f"high_alt/maps/{n}.tif" for n in names]
    assert sorted(f.name for f in (root / prepare.CACHE_SUBDIR).iterdir()) == sorted(
        [f"{n}.cache.json" for n in names] + [f"{n}.x{k}.tif" for n in names for k in cache.LEVELS])

    cache.set_cache_root(None)
    res_ = prepare.ensure_prepared(str(m), str(pre), str(scr), verify=True, check_hashes=True, **QUIET)
    assert not scr.exists() and len(res_["maps"]) == len(SCENES)
    assert sorted(res_["cache_names"].values()) == sorted(names)
    from high_alt.map_prep.geo import open_map
    open_map(res_["maps"], cache=True)                  # the Locator's open (verifies every cache under the names)

    x2 = []
    for s, n, mp in zip(SCENES, names, res_["maps"]):    # each scene's copies hold its own pixels, none overwritten
        src = _read(mp)
        if res < 0.5:                                     # the base copy is this scene's 2 x 2 mean (truncated to uint16)
            want = imgs[s].astype(np.float32).reshape(300, 2, 350, 2).mean(axis=(1, 3))
            assert np.array_equal(src, want.astype(np.uint16))
        else:
            assert np.array_equal(src, imgs[s])
        d, _man, outs = cache.paths_for(mp)
        assert outs[2] == root / prepare.CACHE_SUBDIR / f"{n}.x2.tif"
        h, w = src.shape[0] // 2 * 2, src.shape[1] // 2 * 2
        want2 = np.rint(src[:h, :w].astype(float).reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)))
        got2 = _read(outs[2])
        assert np.array_equal(got2, want2.astype(np.uint16))
        x2.append(got2)
    assert not np.array_equal(x2[0], x2[1]) and not np.array_equal(x2[1], x2[2])


def test_flat_folder_keeps_its_names(tmp_path):
    """Regression guard: a flat folder of unique names gets the file names of map_prep 8.0.0 (no rebuild needed at serve)."""
    m, pre = tmp_path / "map", tmp_path / "pre"
    _write(m / "fine.tif", 0, 0.28)
    _write(m / "coarse.tif", 1, 0.56)
    man = prepare.run(str(m), str(pre), **QUIET)
    root = pre / prepare.SUBDIR
    assert [x["path"] for x in man["maps"]] == ["coarse.tif", "high_alt/maps/fine.base.tif"]
    assert sorted(f.name for f in (root / prepare.MAPS_SUBDIR).iterdir()) == ["fine.base.tif"]
    assert sorted(f.name for f in (root / prepare.CACHE_SUBDIR).iterdir()) == sorted(
        ["coarse.cache.json", "fine.base.cache.json"] + [f"{n}.x{k}.tif" for n in ("coarse", "fine.base") for k in cache.LEVELS])
    res = prepare.ensure_prepared(str(m), str(pre), str(tmp_path / "scratch"), verify=True, check_hashes=True, **QUIET)
    assert res["cache_names"] == {str((m / "coarse.tif").absolute()): "coarse",
                                  str((root / "maps" / "fine.base.tif").absolute()): "fine.base"}
    cache.set_cache_root(res["cache_root"])              # without names (the stems): the same files
    assert [cache.verify(p, **QUIET) for p in res["maps"]]
    assert prepare.artefact_name("BAND.tif") == "BAND" and prepare.artefact_name("a/b/BAND.tif") == "a__b__BAND"


def test_a_real_name_collision_is_still_refused(tmp_path):
    m = tmp_path / "map"
    _write(m / "a__BAND.tif", 0, 0.56)
    _write(m / "a" / "BAND.tif", 1, 0.56)                # artefact name a__BAND as well
    with pytest.raises(RuntimeError, match="would share the cache / base-copy name 'a__BAND'"):
        prepare.run(str(m), str(tmp_path / "pre"), **QUIET)
    assert not (tmp_path / "pre" / prepare.SUBDIR / prepare.CACHE_SUBDIR).exists()
