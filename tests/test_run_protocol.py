"""Serve protocol and altitude dispatch of code/run. Stdlib only, no GPU, no heavy imports.

Run: python3 -m unittest discover tests
"""
import importlib.machinery
import importlib.util
import io as stdio
import os
import subprocess
import sys
import unittest
from collections import namedtuple
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(CODE))

from common import config, pipelines  # noqa: E402

_loader = importlib.machinery.SourceFileLoader("run_entry", str(CODE / "run"))
_spec = importlib.util.spec_from_loader("run_entry", _loader)
run = importlib.util.module_from_spec(_spec)
_loader.exec_module(run)

Fix = namedtuple("Fix", "lat lon confidence")
HEADER = "filename,lat_sc,lon_sc,alt,yaw,pitch,roll,cam_fx,cam_fy,cam_cx,cam_cy\n"


def row(name, alt="300", lat="26.1", lon="72.2"):
    return f"{name},{lat},{lon},{alt},0,0,0,500,500,160,128\n"


class Stub:
    def __init__(self, lat, fail_on=None):
        self.lat, self.fail_on, self.calls = lat, fail_on, []

    def localize_one(self, path, meta):
        self.calls.append((path, meta["filename"]))
        if meta["filename"] == self.fail_on:
            raise RuntimeError("boom")
        return Fix(self.lat, 72.5, 0.9)


def serve(rows, loaded, header=HEADER):
    out = stdio.StringIO()
    run.serve(loaded, stdio.StringIO(header + "".join(rows)), out)
    return out.getvalue().splitlines()


class Dispatch(unittest.TestCase):
    def setUp(self):
        self.low, self.high = Stub(1.0), Stub(2.0)
        self.loaded = {"low": self.low, "high": self.high}

    def test_split_constant(self):
        self.assertEqual(config.ALT_SPLIT_M, 1000.0)

    def test_band_boundaries(self):
        self.assertEqual(serve([row("a.png", "999.9")], self.loaded), ["RESULT,a.png,match,1.00000000,72.50000000,0.900"])
        self.assertEqual(serve([row("b.png", "1000")], self.loaded), ["RESULT,b.png,match,2.00000000,72.50000000,0.900"])
        self.assertEqual(len(self.low.calls), 1)
        self.assertEqual(len(self.high.calls), 1)

    def test_high_band_without_pipeline_is_no_match(self):
        out = serve([row("b.png", "1000"), row("c.png", "1500")], {"low": self.low, "high": None})
        self.assertEqual(out, ["RESULT,b.png,no_match,,,", "RESULT,c.png,no_match,,,"])
        self.assertEqual(self.low.calls, [])

    def test_missing_nan_or_bad_alt_is_no_match(self):
        for alt in ("", "nan", "inf", "abc"):
            out = serve([row("a.png", alt)], self.loaded)
            self.assertEqual(out, ["RESULT,a.png,no_match,,,"], alt)
        no_alt_header = "filename,lat_sc,lon_sc,yaw,pitch,roll,cam_fx,cam_fy,cam_cx,cam_cy\n"
        out = serve(["a.png,26.1,72.2,0,0,0,500,500,160,128\n"], self.loaded, header=no_alt_header)
        self.assertEqual(out, ["RESULT,a.png,no_match,,,"])
        self.assertEqual(self.low.calls + self.high.calls, [])

    def test_image_path_is_in_images_folder(self):
        serve([row("a.png")], self.loaded)
        self.assertEqual(self.low.calls[0][0], os.path.join(config.IMAGES, "a.png"))

    def test_nothing_carried_between_rows(self):
        out = serve([row("a.png", "100"), row("b.png", "1200"), row("c.png", "100")], {"low": self.low, "high": None})
        self.assertEqual([l.split(",")[2] for l in out], ["match", "no_match", "match"])


class Protocol(unittest.TestCase):
    def setUp(self):
        self.loaded = {"low": Stub(1.0, fail_on="bad.png"), "high": None}

    def test_one_result_per_row_in_order(self):
        names = ["a.png", "b.png", "c.png"]
        out = serve([row(n) for n in names], self.loaded)
        self.assertEqual([l.split(",")[1] for l in out], names)

    def test_quoted_comma_in_filename(self):
        out = serve(['"x,y.png",26.1,72.2,300,0,0,0,500,500,160,128\n'], self.loaded)
        self.assertEqual(out, ["RESULT,x,y.png,match,1.00000000,72.50000000,0.900"])
        self.assertEqual(self.loaded["low"].calls[0][1], "x,y.png")

    def test_bad_row_never_kills_the_run(self):
        rows = [row("a.png"), "short.png,1\n", "\n", row("bad.png"), "c.png,x,y,300,0,0,0,500,500,160,128\n", row("d.png")]
        out = serve(rows, self.loaded)
        self.assertEqual([l.split(",")[1] for l in out], ["a.png", "short.png", "bad.png", "c.png", "d.png"])
        self.assertEqual([l.split(",")[2] for l in out], ["match", "no_match", "no_match", "no_match", "match"])

    def test_bad_header_answers_no_match(self):
        out = serve([row("a.png")], self.loaded, header="name,lat\n")
        self.assertEqual(out, ["RESULT,a.png,no_match,,,"])

    def test_empty_stdin(self):
        out = stdio.StringIO()
        self.assertEqual(run.serve(self.loaded, stdio.StringIO(""), out), 0)
        self.assertEqual(out.getvalue(), "")

    def test_main_ready_first_and_stdout_reserved(self):
        out, err, old = stdio.StringIO(), stdio.StringIO(), (sys.stdout, sys.stderr, run.startup)

        def chatty():
            print("library noise")              # goes to sys.stdout: must land on stderr
            return self.loaded
        sys.stdout, sys.stderr, run.startup = out, err, chatty
        try:
            run.main(["serve"], stdin=stdio.StringIO(HEADER + row("a.png")))
        finally:
            sys.stdout, sys.stderr, run.startup = old
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0], "READY")
        self.assertEqual(lines[1:], ["RESULT,a.png,match,1.00000000,72.50000000,0.900"])
        self.assertIn("library noise", err.getvalue())


class Registry(unittest.TestCase):
    def test_missing_pipelines_degrade_to_none(self):
        got = pipelines.load_pipelines()           # pipelines.low_alt does not exist in this PR
        self.assertEqual(got, {"low": None, "high": None})

    def test_one_failing_pipeline_keeps_the_other(self):
        good = Stub(1.0)

        def imp(name):
            if name.endswith("high_alt"):
                raise RuntimeError("weights missing")
            return type("M", (), {"load": staticmethod(lambda: good)})
        got = pipelines.load_pipelines(imp)
        self.assertIs(got["low"], good)
        self.assertIsNone(got["high"])

    def test_startup_failure_is_degraded(self):
        saved = pipelines.load_pipelines
        pipelines.load_pipelines = lambda: (_ for _ in ()).throw(RuntimeError("x"))
        try:
            self.assertEqual(run.startup(), {"low": None, "high": None})
        finally:
            pipelines.load_pipelines = saved


class Subprocess(unittest.TestCase):
    """The real executable, end to end: no pipelines exist yet, so every row is no_match."""

    def test_run_serve(self):
        stdin = HEADER + row("a.png", "100") + row('"x,y.png"', "1200") + "garbage\n"
        r = subprocess.run([sys.executable, "-I", str(CODE / "run"), "serve"], input=stdin, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), ["READY", "RESULT,a.png,no_match,,,", "RESULT,x,y.png,no_match,,,", "RESULT,garbage,no_match,,,"])
        self.assertTrue(os.access(CODE / "run", os.X_OK))

    def test_usage(self):
        r = subprocess.run([sys.executable, "-I", str(CODE / "run")], capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(r.stdout, "")


if __name__ == "__main__":
    unittest.main()


class RestormerCheckpointLoad(unittest.TestCase):
    """The shared thermal loader must use the restricted unpickler (no arbitrary code from a checkpoint)."""

    def test_thermal_prep_loads_with_weights_only_true(self):
        import ast
        src = (CODE / "third_party/newprep/thermal/thermal_prep.py").read_text()
        calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and ast.unparse(n.func) == "torch.load"]
        self.assertEqual(len(calls), 1)
        kw = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
        self.assertEqual(kw.get("weights_only"), "True")
