"""Shared setup of tests/high_alt (run with `python -m pytest tests/high_alt`; numpy and opencv are enough, the rest is skipped or marked gpu).

* code/ goes on sys.path, as code/run does at serve time.
* common.config is pointed at a temporary data root for every test, so a test can never read or write /data.
* `gpu` marks the tests that need torch or the weights; CI deselects them (-m "not gpu"). Test files that need another library (REQUIRES) are not collected when it is missing (the end of the run says which).
"""
import importlib.util
import sys
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[2] / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))       # _synth (synthetic test frames)


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs torch (a CUDA GPU when there is one; the CPU works, slowly) or the model weights; CI deselects it with -m 'not gpu'")


# libraries a test file needs beyond numpy and opencv (CI installs only those): the file is not collected when one is missing
REQUIRES = {
    "test_geometry.py": ("pyproj",), "test_height.py": ("pyproj",), "test_refine.py": ("scipy",), "test_dense.py": ("scipy",),
    "test_bands.py": ("rasterio", "pyproj"), "test_map_reader.py": ("rasterio", "pyproj"), "test_map_reader_cache.py": ("rasterio", "pyproj"),
    "test_map_cache.py": ("rasterio",), "test_base_map.py": ("rasterio",), "test_area.py": ("pyproj", "scipy"),
    "test_cache_fallback.py": ("torch", "rasterio", "pyproj", "scipy"), "test_cache_sigma.py": ("torch", "rasterio", "pyproj", "scipy"),
}


def _missing(mods):
    return [m for m in mods if importlib.util.find_spec(m) is None]


IGNORED = {}


def pytest_ignore_collect(collection_path, config):
    """Not collected (importing them would fail) when a library they need is missing; the header of the run lists them."""
    gone = _missing(REQUIRES.get(Path(str(collection_path)).name, ()))
    if gone:
        IGNORED[Path(str(collection_path)).name] = gone
        return True
    return None


def pytest_terminal_summary(terminalreporter):
    for n, g in sorted(IGNORED.items()):
        terminalreporter.write_line(f"tests/high_alt: {n} not collected, missing library: {', '.join(g)}")


@pytest.fixture(autouse=True)
def data_root(tmp_path, monkeypatch):
    """A temporary /data: common.config's folders live under tmp_path for the length of the test."""
    from common import config
    root = tmp_path / "data"
    for name, sub in (("DATA_ROOT", ""), ("MAP", "map"), ("MODELS", "models"), ("PREPROCESS", "preprocess"), ("DATASET", "dataset")):
        monkeypatch.setattr(config, name, str(root / sub) if sub else str(root))
    monkeypatch.setattr(config, "IMAGES", str(root / "dataset" / "images"))
    return root
