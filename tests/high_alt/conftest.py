"""Shared setup of tests/high_alt (run with `python -m pytest tests/high_alt`; numpy and opencv are enough, the rest is skipped or marked gpu).

* code/ goes on sys.path, as code/run does at serve time.
* common.config is pointed at a temporary data root for every test, so a test can never read or write /data.
* `gpu` marks the tests that need torch with CUDA (and the weights); they are skipped when it is not there.
"""
import sys
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[2] / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))       # _synth (synthetic test frames)


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs torch with CUDA (and, for some, the model weights); skipped without it")


def _cuda():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:                                           # noqa: BLE001
        return False


def pytest_collection_modifyitems(config, items):
    if _cuda():
        return
    skip = pytest.mark.skip(reason="needs CUDA (marked gpu)")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def data_root(tmp_path, monkeypatch):
    """A temporary /data: common.config's folders live under tmp_path for the length of the test."""
    from common import config
    root = tmp_path / "data"
    for name, sub in (("DATA_ROOT", ""), ("MAP", "map"), ("MODELS", "models"), ("PREPROCESS", "preprocess"), ("DATASET", "dataset")):
        monkeypatch.setattr(config, name, str(root / sub) if sub else str(root))
    monkeypatch.setattr(config, "IMAGES", str(root / "dataset" / "images"))
    return root
