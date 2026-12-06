"""low_alt 2.3.0: serve checks the map artefacts code/preprocess wrote and never builds them; run serve stops before READY when no
pipeline loads. 2.4.0: B's tile indexes (b_index.check) are essential with B on. CPU only, no weights."""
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
    if b:                                       # B's indexes as b_index.build leaves them (empty shards)
        (pre / "B").mkdir()
        (pre / "B" / "b_manifest.json").write_text(json.dumps({"map_files": [os.path.relpath(p, m) for p in maps]}))
        for i in ("idx_d1", "idx_cfga"):
            d = pre / "B" / i
            d.mkdir()
            (d / "manifest.json").write_text(json.dumps({"version": 2, "sizes": [160, 226]}))
            (d / "L160.x1.npz").write_bytes(b"")
            (d / "L226.x1.npz").write_bytes(b"")
            np.savez(d / "whiten_d1024.npz", mu_160=np.zeros(2), W_160=np.zeros((2, 2)), mu_226=np.zeros(2), W_226=np.zeros((2, 2)))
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
    ("B/b_manifest.json", "b_manifest.json"),                   # 2.4.0: B's indexes, with B on
    ("B/idx_cfga/manifest.json", "idx_cfga/manifest.json"),
    ("B/idx_d1/L226.x1.npz", "shards of sizes [226]"),
    ("B/idx_d1/whiten_d1024.npz", "whiten_d1024.npz"),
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
    assets.require(pre, m, logs.append, b_subdir=None)                         # B off: its indexes are not looked for, no raise
    assert sum("optional artefact missing" in x for x in logs) == 1
    with pytest.raises(RuntimeError, match="b_manifest.json"):                 # B on (the default): missing indexes stop
        assets.require(pre, m, lambda *_: None)


def test_b_index_for_another_map_or_without_whitening_stops(tmp_path):
    m, pre = _complete(tmp_path)
    np.savez(os.path.join(pre, "B", "idx_cfga", "whiten_d1024.npz"), mu_160=np.zeros(2), W_160=np.zeros((2, 2)))
    _map(os.path.join(m, "scene_c.tif"))
    missing, _ = assets.check(pre, m)
    assert any("B indexes for the current map files" in x for x in missing)
    assert any("no whitening for sizes [226]" in x for x in missing)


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


def test_b_config_a_loads_dinov2_from_the_local_hub_folder_without_network(tmp_path):
    """low_alt 3.0.1: B's Config A must not reach github.com (torch.hub's "owner/repo" form does) nor write TORCH_HOME (read-only)."""
    hub = tmp_path / "torch" / "hub" / "facebookresearch_dinov2_main"
    hub.mkdir(parents=True)
    (hub / "hubconf.py").write_text(
        "import torch.nn as nn\n"
        "class _Attn(nn.Module):\n    def __init__(self):\n        super().__init__(); self.qkv = nn.Linear(4, 12); self.proj = nn.Linear(4, 4)\n"
        "class _Blk(nn.Module):\n    def __init__(self):\n        super().__init__(); self.attn = _Attn()\n"
        "class _M(nn.Module):\n    def __init__(self):\n        super().__init__(); self.blocks = nn.ModuleList([_Blk() for _ in range(12)])\n"
        "def dinov2_vitb14(**k):\n    return _M()\n")
    os.chmod(tmp_path / "torch" / "hub", 0o555)
    try:
        r = _run(f"""
            import sys, types, urllib.request, torch.hub
            def no_net(*a, **k):
                raise AssertionError("network access: " + repr(a[:1]))
            urllib.request.urlopen = torch.hub.urlopen = no_net
            sys.modules["peft"] = types.SimpleNamespace(LoraConfig=lambda **k: k, get_peft_model=lambda m, cfg: m)
            sys.path.insert(0, {os.path.join(os.path.abspath(CODE), 'low_alt', 'third_party', 'b_backend', 'samf_cfog')!r})
            from pipeline import embedders
            m = embedders._build_lora_dinov2("cpu")
            print("ok", type(m).__name__)
        """, dict(TORCH_HOME=str(tmp_path / "torch")))
    finally:
        os.chmod(tmp_path / "torch" / "hub", 0o755)
    assert r.returncode == 0 and "ok _M" in r.stdout, (r.stdout, r.stderr[-2000:])
    assert sorted(os.listdir(tmp_path / "torch" / "hub")) == ["facebookresearch_dinov2_main"]       # nothing written (no trusted_list)
