"""The high-altitude preprocessing must call nadir.invert_map with the same round-trip tolerance as the low-altitude one. With the default
0.01 px, OpenCV 4.10's fixed-point cv2.remap leaves only about 25 % of the sensor valid (measured on the Orin), which broke the high-altitude
answers. Read from the source with ast (stdlib only, no cv2/numpy import)."""
import ast
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent / "code"


def _const(path, name):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path}")


class InvertTolerance(unittest.TestCase):
    def test_same_tolerance_in_both_pipelines(self):
        low = _const(CODE / "uav_prep" / "prep_v2.py", "INVERT_TOL_PX")
        high = _const(CODE / "pipelines" / "high_alt" / "ppt" / "preprocess" / "__init__.py", "INVERT_TOL_PX")
        self.assertEqual(low, high)
        self.assertGreaterEqual(high, 0.05)

    def test_high_alt_passes_the_tolerance(self):
        src = (CODE / "pipelines" / "high_alt" / "ppt" / "preprocess" / "__init__.py").read_text(encoding="utf-8")
        calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "_invert_map"]
        self.assertTrue(calls, "the high-altitude preprocessing no longer calls _invert_map")
        for call in calls:
            kw = {k.arg: k.value for k in call.keywords}
            self.assertIn("tol", kw, "invert_map called without tol= (the 0.01 px default drops 75 % of the frame)")
            self.assertEqual(getattr(kw["tol"], "id", None), "INVERT_TOL_PX")


if __name__ == "__main__":
    unittest.main()
