"""M3: run the vendored nadir.py unchanged and keep its internal values.

nadir.py is a script (argparse at module level), so it is executed with runpy and
patched sys.argv. runpy returns the script's globals, which include the matrices it
actually used (H, Rot, S, s, f, center, size) and its outputs (tile, valid). M4 needs
those to work out where every tile pixel is on the ground.
"""
import contextlib
import io
import runpy
import sys
from pathlib import Path

NADIR_PY = Path(__file__).resolve().parent / "nadir.py"


def run_nadir(raw_path, tile_path, calib_path, tilt, tilt_dir):
    """Run nadir.py on one frame; writes tile_path and returns nadir.py's globals."""
    argv = sys.argv
    sys.argv = [str(NADIR_PY), str(raw_path), str(tile_path), "--calib", str(calib_path),
                "--tilt", repr(float(tilt)), "--tilt-dir", repr(float(tilt_dir))]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ns = runpy.run_path(str(NADIR_PY), run_name="__main__")
    finally:
        sys.argv = argv
    ns["_stdout"] = buf.getvalue().strip()
    return ns
