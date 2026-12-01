"""The TAD x2 checkpoint is optional: when it is missing the tiles and queries are area-average pooled (cv2.INTER_AREA) and the
tile index and `load_tad` no longer fail. Stdlib + numpy only, no torch, no weights.

Run: python3 -m unittest discover tests
"""
import contextlib
import hashlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(CODE))

try:
    import numpy  # noqa: F401
except ImportError:                      # pragma: no cover
    numpy = None


@unittest.skipIf(numpy is None, "numpy not installed")
class TadOptional(unittest.TestCase):
    def test_sha16_of_a_missing_file_is_none(self):
        from map_prep import sat_tiles
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(sat_tiles._sha16(os.path.join(tmp, "tad_x2_epoch13.pth")))

    def test_sha16_of_a_file_is_unchanged(self):
        from map_prep import sat_tiles
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "f.bin")
            Path(p).write_bytes(b"abc" * 1000)
            self.assertEqual(sat_tiles._sha16(p), hashlib.sha256(b"abc" * 1000).hexdigest()[:16])

    def test_load_tad_with_a_missing_checkpoint_returns_none_and_warns(self):
        from uav_prep import uav_query
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ):
            os.environ.pop("GEOLOC_TAD", None)
            os.environ.pop("GEOLOC_DUMMY_WEIGHTS", None)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertIsNone(uav_query.load_tad(tmp))
        self.assertIn("TAD checkpoint", err.getvalue())
        self.assertIn("area-average pooled", err.getvalue())

    def test_load_tad_off_still_returns_none(self):
        from uav_prep import uav_query
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"GEOLOC_TAD": "off"}):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertIsNone(uav_query.load_tad(tmp))

    def test_the_dummy_weights_smoke_test_is_not_short_circuited(self):
        """GEOLOC_DUMMY_WEIGHTS=1 builds TAD with random weights and reads no file: a missing file must not turn it into None."""
        src = (CODE / "uav_prep" / "uav_query.py").read_text()
        self.assertIn('os.environ.get("GEOLOC_DUMMY_WEIGHTS") != "1"', src)


if __name__ == "__main__":
    unittest.main()
