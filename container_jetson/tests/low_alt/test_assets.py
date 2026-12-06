"""low_alt 2.3.0: serve checks the map artefacts code/preprocess wrote and never builds them; run serve stops before READY when no
pipeline loads. CPU only, no weights."""
import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from low_alt import assets, serve_support as S  # noqa: E402

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code")


def _map(path):
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", width=64, height=64, count=1, dtype="uint16", crs="EPSG:32643",
                       transform=from_origin(300000.0, 2120000.0, 0.28, 0.28)) as d:
        d.write(np.ones((64, 64), np.uint16), 1)


def _complete(tmp_path, b=True):
    """A map folder and a preprocess/low_alt folder holding every essential artefact (empty files stand in for the real ones)."""
    m, pre = tmp_path / "map", tmp_path / "pre" / "low_alt"
    m.mkdir()
    pre.mkdir(parents=True)
    _map(m / "scene_a.tif")
    _map(m / "scene_b.tif")
    maps = S.map_files(str(m))
    (pre / "map_manifest.json").write_text(json.dumps({"map_files": [os.path.relpath(p, m) for p in maps]}))
    for p in maps:
        for f in S.PYRAMID_FACTORS:
            q = S.pyramid_path(p, f, str(m), str(pre / "pyramid"))
            os.makedirs(os.path.dirname(q), exist_ok=True)
            open(q, "w").close()
            open(q + ".done", "w").close()
    for bank in ("samf", "cfga"):
        (pre / bank / "tiles").mkdir(parents=True)
        for k in range(3):
            (pre / bank / "tiles" / f"L{k:02d}.npz").write_bytes(b"")
    (pre / "whiten").mkdir()
    (pre / "ladder").mkdir()
    if b:
        for i in ("idx_d1", "idx_cfga"):
            (pre / "B" / i).mkdir(parents=True)
    return str(m), str(pre)


def test_complete_artefacts_pass(tmp_path):
    m, pre = _complete(tmp_path)
    assert assets.check(pre, m) == ([], [])
    logs = []
    assets.require(pre, m, logs.append)
    assert logs == [f"low_alt map artefacts present in {pre}"]


@pytest.mark.parametrize("remove, says", [
    ("map_manifest.json", "map_manifest.json"),
    ("pyramid/scene_b_x64.tif.done", "pyramid cop"),
    ("samf/tiles", "tile bank"),
    ("cfga/tiles/L02.npz", "same levels"),
    ("whiten", "whiten"),
])
def test_missing_essential_artefact_stops(tmp_path, remove, says):
    import shutil
    m, pre = _complete(tmp_path)
    p = os.path.join(pre, remove)
    shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    with pytest.raises(RuntimeError, match="Serve does not build") as e:
        assets.require(pre, m, lambda *_: None)
    assert says in str(e.value)


def test_artefacts_for_another_map_stop(tmp_path):
    m, pre = _complete(tmp_path)
    _map(os.path.join(m, "scene_c.tif"))
    missing, _ = assets.check(pre, m)
    assert any("current map files" in x for x in missing) and any("pyramid" in x for x in missing)


def test_optional_artefacts_only_log(tmp_path):
    import shutil
    m, pre = _complete(tmp_path, b=False)
    shutil.rmtree(os.path.join(pre, "ladder"))
    logs = []
    assets.require(pre, m, logs.append)                                        # no raise
    assert sum("optional artefact missing" in x for x in logs) == 3
    assert assets.check(pre, m, b_subdir=None)[1] == [x for x in assets.check(pre, m)[1] if "ladder" in x]   # B off: not looked for


def _run(src, env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("GEOLOC_")}
    e.update(env, PYTHONPATH=os.path.abspath(CODE), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-c", textwrap.dedent(src)], env=e, capture_output=True, text=True, timeout=300)


def test_localizer_load_stops_before_loading_models(tmp_path):
    pytest.importorskip("cv2")
    m = tmp_path / "map"
    m.mkdir()
    _map(m / "scene.tif")
    r = _run("""
        import sys
        from low_alt.locate import Localizer
        try:
            Localizer().load()
        except RuntimeError as e:
            print("RAISED", e)
        print("torch" in sys.modules)
    """, {"GEOLOC_MAP_DIR": str(m), "GEOLOC_PREPROCESS_DIR": str(tmp_path / "pre"), "GEOLOC_MODELS_DIR": str(tmp_path / "models")})
    assert r.returncode == 0, r.stderr
    assert "RAISED low_alt map artefacts missing" in r.stdout and "Serve does not build" in r.stdout
    assert r.stdout.strip().endswith("False"), "the check must come before any model is loaded"


def test_run_serve_stops_without_ready_when_no_pipeline_loads(tmp_path):
    r = _run(f"""
        import runpy, sys, types
        import altitude_router
        stub = types.SimpleNamespace(__name__="stub", load=lambda: None, localize_one=lambda *a: None)
        altitude_router._import_pipeline = lambda name: stub
        sys.argv = ["run", "serve"]
        runpy.run_path({os.path.join(os.path.abspath(CODE), 'run')!r}, run_name="__main__")
    """, {})
    assert r.returncode == 1 and "READY" not in r.stdout and "no pipeline could load" in r.stderr, (r.stdout, r.stderr)
