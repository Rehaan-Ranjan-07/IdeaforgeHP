"""New in the Jetson port (high_alt 7.0.0, 2026-12-04): altitude router, serve's metadata conversion, the OpenCV 5
remap numerics on OpenCV 4.x (image_proc.cv_compat), and the preprocess manifest version check."""
import json
import math

import numpy as np
import pytest


# ----------------------------------------------------------------------------- altitude_router.route
def test_route_thresholds_and_bad_alt_fallback():
    import altitude_router as ar
    assert ar.route({"alt": "300"}, split_m=300.0, fallback="high") == "high"          # at the split: high
    assert ar.route({"alt": "299.99"}, split_m=300.0, fallback="high") == "low"
    assert ar.route({"alt": 1200.0}, split_m=300.0, fallback="low") == "high"         # numbers work too
    assert ar.route({"alt": "120"}, split_m=100.0, fallback="high") == "high"         # the split is a parameter
    for bad in ({}, {"alt": ""}, {"alt": "abc"}, {"alt": None}, {"alt": "nan"}, {"alt": float("nan")}):
        assert ar.route(bad, split_m=300.0, fallback="high") == "high", bad
        assert ar.route(bad, split_m=300.0, fallback="low") == "low", bad


# ----------------------------------------------------------------------------- runner.serve.meta_from_strings
def test_meta_from_strings_numeric_columns_only():
    from high_alt.runner.serve import NUMERIC_COLUMNS, meta_from_strings
    row = {c: "1.5" for c in NUMERIC_COLUMNS}
    row.update(filename="0001.png", pitch="352", cam_fx="200", alt_takeoff_pt_dem="NA", extra="12")
    m = meta_from_strings(row)
    assert m["filename"] == "0001.png" and isinstance(m["filename"], str)
    assert m["extra"] == "12"                                       # not a pipeline column: stays a string
    assert m["pitch"] == 352.0 and type(m["pitch"]) is float        # not wrapped to -8
    assert m["cam_fx"] == 200.0 and type(m["cam_fx"]) is float      # v7 / pandas gave int; every reader float()s it
    assert math.isnan(m["alt_takeoff_pt_dem"])                      # pandas NA token
    assert all(type(m[c]) is float for c in NUMERIC_COLUMNS)
    assert m["lat_sc"] == 1.5


# ----------------------------------------------------------------------------- image_proc.cv_compat.remap
def test_cv_compat_remap_agrees_with_cv2_on_smooth_ramp():
    import cv2
    from high_alt.image_proc.cv_compat import remap
    h, w = 64, 80
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = (3.0 * xx + 2.0 * yy).astype(np.float32)                  # smooth ramp: slope 3 / 2 per px
    rng = np.random.default_rng(0)
    mx = rng.uniform(2, w - 3, (40, 50)).astype(np.float32)
    my = rng.uniform(2, h - 3, (40, 50)).astype(np.float32)
    ours = remap(img, mx, my, cv2.INTER_LINEAR)
    ref = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
    # OpenCV 4.x rounds coordinates to 1/32 px: on this ramp that is at most (3 + 2) / 64 in value
    assert np.abs(ours - ref).max() <= (3.0 + 2.0) / 64 + 1e-4
    assert np.allclose(ours, 3.0 * mx + 2.0 * my, atol=1e-3)        # exact sample positions


def test_cv_compat_remap_exact_subpixel():
    import cv2
    from high_alt.image_proc.cv_compat import remap
    img = np.tile(np.arange(16, dtype=np.float32), (8, 1))           # value = x
    mx = np.full((1, 1), 7.016, np.float32)
    my = np.full((1, 1), 3.0, np.float32)
    assert abs(float(remap(img, mx, my, cv2.INTER_LINEAR)[0, 0]) - 7.016) < 1e-4    # OpenCV 4.10 cv2.remap: 7.03125
    # (no such check for INTER_CUBIC: OpenCV's Keys kernel uses A = -0.75, which does not reproduce a linear ramp)


# ----------------------------------------------------------------------------- map_prep.prepare.load_manifest
def test_load_manifest_rejects_wrong_format_version(tmp_path):
    from high_alt import map_prep
    from high_alt.map_prep.prepare import load_manifest
    pre, maps = tmp_path / "preprocess", tmp_path / "map"
    (pre / "high_alt" / "map_cache").mkdir(parents=True)
    maps.mkdir()
    (maps / "m.tif").write_bytes(b"")
    man = dict(format_version=map_prep.FORMAT_VERSION, maps=[dict(base="map", path="m.tif")],
               cache_root=dict(base="preprocess", path="high_alt/map_cache"))
    path = pre / "high_alt" / "manifest.json"
    path.write_text(json.dumps(man))
    assert load_manifest(pre, maps)["maps"] == [str((maps / "m.tif").absolute())]   # the right version loads
    for bad in (map_prep.FORMAT_VERSION + 1, str(map_prep.FORMAT_VERSION), None):
        path.write_text(json.dumps(dict(man, format_version=bad)))
        with pytest.raises(RuntimeError, match="format_version"):
            load_manifest(pre, maps)
