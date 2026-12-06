"""low_alt.madcow_np (prep_v2's default MaDCoW since low_alt 1.1.0) against the vendored third_party/newprep/tirpp/madcow.py.

Version 1.1.0 (2026-12-04). Needs torch (the reference); skipped without it.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tirpp import madcow as vendored                                   # noqa: E402  torch reference (vendored)
from tirpp.geometry import Camera                                      # noqa: E402
from low_alt import madcow_np                                          # noqa: E402
from test_madcow_np import META, _torch_numerics, scene               # noqa: E402

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code")


@pytest.mark.parametrize("seed", [0, 6])
def test_low_alt_warp_bit_identical_to_vendored_torch(seed):
    """Torch-exact numerics (x86: torch's own dot / cos / sin / sqrt injected) -> same mesh, maps, mask."""
    torch.set_num_threads(1)
    img = scene(seed)
    cam = Camera.from_metadata_row(META)
    ref = vendored.MaDCoWWarper(cam, mode="rect").prepare(img)
    got = madcow_np.MaDCoWWarper(cam, mode="rect", numerics=_torch_numerics()).prepare(img)
    for k in ("_P", "map_x", "map_y", "mask"):
        assert np.array_equal(getattr(got, k), getattr(ref, k)), k
    assert np.array_equal(got.undistort(img), ref.undistort(img))       # both use plain cv2.remap


def _prep_v2_madcow_module(env):
    code = ("import low_alt.prep_v2 as p; m = p._tirpp()[2]; print(m.__name__ if m else None)")
    e = {k: v for k, v in os.environ.items() if not k.startswith("GEOLOC_PREP")}
    e.update(env)
    r = subprocess.run([sys.executable, "-c", code], cwd=CODE, env=e, capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr


def test_prep_v2_selects_madcow_implementation():
    assert _prep_v2_madcow_module({"GEOLOC_PREP": "v2", "GEOLOC_PREP_MADCOW": "1"})[1] == "low_alt.madcow_np"
    assert _prep_v2_madcow_module({"GEOLOC_PREP": "v2", "GEOLOC_PREP_MADCOW": "1",
                                   "GEOLOC_PREP_MADCOW_IMPL": "torch"})[1] == "tirpp.madcow"
    assert _prep_v2_madcow_module({"GEOLOC_PREP": "v2"})[1] == "None"
    rc, _, err = _prep_v2_madcow_module({"GEOLOC_PREP": "v2", "GEOLOC_PREP_MADCOW_IMPL": "numpy"})
    assert rc != 0 and "silently ignored" in err                        # set without MaDCoW on: fails loudly
    rc, _, err = _prep_v2_madcow_module({"GEOLOC_PREP": "v2", "GEOLOC_PREP_MADCOW": "1", "GEOLOC_PREP_MADCOW_IMPL": "jax"})
    assert rc != 0 and "GEOLOC_PREP_MADCOW_IMPL" in err
