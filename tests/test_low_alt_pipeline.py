"""code/pipelines/low_alt: frozen files, import wiring, dispatch, per-image rules. Stdlib only: no GPU, torch, cv2, numpy or rasterio needed
(the heavy modules are stubbed in sys.modules by these tests, and only here).

Run: python3 -m unittest discover tests
"""
import ast
import contextlib
import hashlib
import importlib
import importlib.machinery
import importlib.util
import io as stdio
import json
import math
import os
import sys
import tempfile
import unittest
from collections import namedtuple
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(CODE))
PKG = CODE / "pipelines" / "low_alt"

from common import config  # noqa: E402

_loader = importlib.machinery.SourceFileLoader("run_entry_lowalt", str(CODE / "run"))
_spec = importlib.util.spec_from_loader("run_entry_lowalt", _loader)
run = importlib.util.module_from_spec(_spec)
_loader.exec_module(run)

# Pinned: both files are byte-identical to the validated bundle. A change to either is a change of method and must be deliberate.
SHA256 = {
    "constants.json": "61d8a18c07f2ecec38bd75892d3e707e7b141c334e458a6cd2d3951133733568",
    "rule/frozen_R2na_x3.json": "9f62d754c2b2747c3ceaa0a300a2d46b2e9aa45d75f586a176266375bc0df886",
}
HEAVY = {"torch", "cv2", "rasterio", "peft", "transformers", "numpy"}
LOCAL_TOP = {p.name for p in CODE.iterdir() if p.is_dir() and (p / "__init__.py").exists()}
# resolved at run time from folders the code puts on sys.path (the EfficientLoFTR checkout under /data/models/minima/repos)
EXTERNAL = {"src"}
THIRD_PARTY = HEAVY | EXTERNAL

Fix = namedtuple("Fix", "lat lon confidence")
HEADER = "filename,lat_sc,lon_sc,alt,yaw,pitch,roll,cam_fx,cam_fy,cam_cx,cam_cy\n"


def py_files():
    return sorted(PKG.rglob("*.py"))


@contextlib.contextmanager
def isolated(stub=("numpy", "cv2", "torch", "rasterio")):
    """Heavy modules stubbed, environment and sys.modules restored afterwards (prep_v2 reads the environment at import time)."""
    saved_mods, saved_env = dict(sys.modules), dict(os.environ)
    try:
        for name in stub:
            sys.modules[name] = mock.MagicMock(name=name)
        for name in [m for m in sys.modules if m == "pipelines" or m.startswith("pipelines.")
                     or m.split(".")[0] in ("uav_prep", "retrieval", "map_prep")]:
            del sys.modules[name]
        yield
    finally:
        for name in set(sys.modules) - set(saved_mods):
            del sys.modules[name]
        sys.modules.update(saved_mods)
        os.environ.clear()
        os.environ.update(saved_env)


class Frozen(unittest.TestCase):
    def test_sha256_pins(self):
        for rel, want in SHA256.items():
            with self.subTest(file=rel):
                self.assertEqual(hashlib.sha256((PKG / rel).read_bytes()).hexdigest(), want)

    def test_rule_values_are_those_of_the_validated_rule(self):
        """Only the source_dev_csv note (a local path) was edited. Every fitted value is the validated one: this digest is of the
        canonical JSON of all other fields, taken from the validated file before the path was removed."""
        d = json.loads((PKG / "rule/frozen_R2na_x3.json").read_text())
        canon = json.dumps({k: v for k, v in d.items() if k != "source_dev_csv"}, sort_keys=True, separators=(",", ":"))
        self.assertEqual(hashlib.sha256(canon.encode()).hexdigest(), "bd1e00e410af897aaa823ba5caaad6024e013be1165786fc6cdcf859e5a902dc")

    def test_constants_name_the_files_that_exist(self):
        c = json.loads((PKG / "constants.json").read_text())
        self.assertTrue((PKG / c["rule"]).is_file())
        self.assertTrue((PKG / "matchers" / (c["x3"]["matcher"] + ".py")).is_file())

    def test_only_the_used_matcher_is_kept(self):
        self.assertEqual(sorted(p.name for p in (PKG / "matchers").glob("*.py")), ["__init__.py", "minima_eloftr.py"])

    def test_no_stray_files_in_the_serve_path_besides_code_and_data(self):
        names = {p.relative_to(PKG).as_posix() for p in PKG.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
        self.assertEqual(names, {"__init__.py", "cfog.py", "locate.py", "multicrop.py", "rule.py", "constants.json",
                                 "rule/frozen_R2na_x3.json", "matchers/__init__.py", "matchers/minima_eloftr.py"})


class StaticImports(unittest.TestCase):
    @staticmethod
    def top_defs(path):
        tree = ast.parse(path.read_text())
        out = set()
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                out.add(n.name)
            elif isinstance(n, ast.Assign):
                out.update(t.id for t in n.targets if isinstance(t, ast.Name))
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                out.update((a.asname or a.name).split(".")[0] for a in n.names)
        return out

    @staticmethod
    def module_file(dotted):
        p = CODE.joinpath(*dotted.split("."))
        if (p / "__init__.py").is_file():
            return p / "__init__.py"
        return p.with_suffix(".py") if p.with_suffix(".py").is_file() else None

    def test_every_import_resolves(self):
        stdlib = set(sys.stdlib_module_names)
        for f in py_files():
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.Import):
                    mods = [(a.name, []) for a in n.names]
                elif isinstance(n, ast.ImportFrom):
                    self.assertEqual(n.level, 0, f"{f.name}:{n.lineno} relative import")
                    mods = [(n.module, [a.name for a in n.names])]
                else:
                    continue
                for mod, names in mods:
                    top = mod.split(".")[0]
                    with self.subTest(file=f.name, line=n.lineno, module=mod):
                        if top in stdlib or top in THIRD_PARTY:
                            continue
                        self.assertIn(top, LOCAL_TOP)
                        mf = self.module_file(mod)
                        self.assertIsNotNone(mf, f"{mod} is not a module under code/")
                        for name in names:
                            sub = self.module_file(mod + "." + name)
                            self.assertTrue(sub is not None or name in self.top_defs(mf), f"{mod}.{name} not found")

    def test_package_init_files_import_nothing_heavy_at_module_level(self):
        for f in (CODE / "pipelines" / "__init__.py", PKG / "__init__.py"):
            for n in ast.parse(f.read_text()).body:
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    self.fail(f"{f}: module-level import at line {n.lineno}")

    def test_prep_environment_is_set_before_prep_v2_is_imported(self):
        tree = ast.parse((PKG / "locate.py").read_text())
        load = next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "Localizer"
                    for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "load")
        env_line = pop_line = import_line = None
        for n in ast.walk(load):
            if isinstance(n, ast.Call) and ast.unparse(n.func) == "os.environ.update" and ast.unparse(n.args[0]) == "c['prep']":
                env_line = n.lineno
            if isinstance(n, ast.Call) and ast.unparse(n.func) == "os.environ.pop" and ast.unparse(n.args[0]) == "'GEOLOC_PREP_CACHE'":
                pop_line = n.lineno
            if isinstance(n, ast.ImportFrom) and n.module == "uav_prep" and any(a.name == "prep_v2" for a in n.names):
                import_line = n.lineno
        self.assertTrue(env_line and pop_line and import_line)
        self.assertLess(env_line, import_line)
        self.assertLess(pop_line, import_line)
        # nothing at module level of any file in the package imports prep_v2 (or anything that does) ahead of load()
        for f in py_files():
            for n in ast.parse(f.read_text()).body:
                if isinstance(n, ast.ImportFrom) and n.module in ("uav_prep", "uav_prep.prep_v2"):
                    self.fail(f"{f.name}:{n.lineno} imports uav_prep at module level")


class PerImageRules(unittest.TestCase):
    def test_last_is_written_never_read(self):
        for f in py_files():
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.Attribute) and n.attr == "last":
                    with self.subTest(file=f.name, line=n.lineno):
                        self.assertIsInstance(n.ctx, ast.Store)

    def test_localize_one_signature_matches_what_run_calls(self):
        tree = ast.parse((PKG / "locate.py").read_text())
        fn = next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "Localizer"
                  for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "localize_one")
        self.assertEqual([a.arg for a in fn.args.args][:3], ["self", "image_path", "meta"])

    def test_nothing_in_the_package_writes_to_disk(self):
        banned = ("imwrite", "np.save", "numpy.save", "savez", "makedirs", "mkdir", "tempfile", "shutil", "to_csv", "pickle.dump", "write_bytes")
        for f in py_files():
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.Call):
                    src = ast.unparse(n.func)
                    with self.subTest(file=f.name, line=n.lineno):
                        self.assertFalse(any(b in src for b in banned), src)
                        if src == "open" and len(n.args) > 1 and isinstance(n.args[1], ast.Constant):
                            self.assertNotIn("w", str(n.args[1].value))
                            self.assertNotIn("a", str(n.args[1].value))

    def test_no_ground_truth_is_read(self):
        for f in py_files():
            self.assertNotIn("gtruth", f.read_text(), f.name)


class Rule(unittest.TestCase):
    """rule.py imports numpy at module level; signals() itself is pure python, so it is tested with numpy stubbed. prob()/answer() are
    checked against a pure-python re-implementation of the same logistic when numpy is installed."""

    X1 = dict(peak=0.30, margin=0.10, psr=6.0, shift_m=50.0, level_m=500.0, winner_score=0.6, n_crops=2)
    X3 = dict(winner_src="vote", winner_src_rank=3, x3_inliers=40, x3_inlier_ratio=0.5, x3_agree_cfog1=False, x3_runner_ratio=0.25)

    def rule_module(self):
        with isolated(stub=("numpy",)):
            return importlib.import_module("pipelines.low_alt.rule")

    def test_signals(self):
        s = self.rule_module().Rule.signals(self.X1, self.X3, 0.3)
        self.assertEqual(set(s), set(json.loads((PKG / "rule/frozen_R2na_x3.json").read_text())["feats"]))
        self.assertAlmostEqual(s["peak2"], 0.20)
        self.assertAlmostEqual(s["shift_frac"], 0.1)
        self.assertEqual(s["from_vote"], 1.0)
        self.assertAlmostEqual(s["log_rank"], math.log1p(3))
        self.assertAlmostEqual(s["x3_log_inliers"], math.log1p(40))
        self.assertEqual(s["x3_agree_cfog1"], 0.0)
        self.assertEqual(s["n_crops"], 2.0)
        self.assertEqual(s["texture"], 0.3)

    def test_signals_sq_source_and_negative_rank(self):
        x3 = dict(self.X3, winner_src="sq", winner_src_rank=-1, x3_inliers=-2, x3_agree_cfog1=True)
        s = self.rule_module().Rule.signals(self.X1, x3, 0.0)
        self.assertEqual((s["from_vote"], s["log_rank"], s["x3_log_inliers"], s["x3_agree_cfog1"]), (0.0, 0.0, 0.0, 1.0))

    def test_frozen_file_is_well_formed(self):
        r = json.loads((PKG / "rule/frozen_R2na_x3.json").read_text())
        self.assertEqual(len(r["w"]), len(r["feats"]) + 1)
        self.assertEqual(len(r["mu"]), len(r["feats"]))
        self.assertEqual(len(r["sd"]), len(r["feats"]))
        self.assertTrue(0 < r["cut"] < 1)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy not installed")
    def test_prob_and_answer_match_a_pure_python_logistic(self):
        r = json.loads((PKG / "rule/frozen_R2na_x3.json").read_text())
        mod = importlib.import_module("pipelines.low_alt.rule")
        rule = mod.Rule(str(PKG / "rule/frozen_R2na_x3.json"))
        for x1, x3, tex in ((self.X1, self.X3, 0.3), (dict(self.X1, peak=0.05, margin=0.0, psr=1.0), dict(self.X3, x3_inliers=0, x3_inlier_ratio=0.0), 0.1)):
            sig = mod.Rule.signals(x1, x3, tex)
            z = r["w"][0] + sum(r["w"][i + 1] * (sig[k] - r["mu"][i]) / r["sd"][i] for i, k in enumerate(r["feats"]))
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            ok, got = rule.answer(sig)
            self.assertAlmostEqual(got, p, places=9)
            self.assertEqual(ok, p >= r["cut"])


class Wiring(unittest.TestCase):
    """load() with the heavy libraries stubbed: every import in the serve path resolves and the environment is in place first."""

    def test_load_reaches_the_map_check_after_all_imports_resolve(self):
        with isolated(), tempfile.TemporaryDirectory() as tmp:
            os.environ["GEOLOC_PREP_CACHE"] = os.path.join(tmp, "cache")     # must be dropped by load()
            for k in ("GEOLOC_PREP", "GEOLOC_PREP_THERMAL", "GEOLOC_PREP_MADCOW", "GEOLOC_PREP_WALLIS", "GEOLOC_TAD", "GEOLOC_PYR_X2"):
                os.environ.pop(k, None)
            with mock.patch.object(config, "MODELS", tmp + "/models"), mock.patch.object(config, "PREPROCESS", tmp + "/pre"), \
                    mock.patch.object(config, "MAP", tmp + "/map"):
                low_alt = importlib.import_module("pipelines.low_alt")
                with self.assertRaises(FileNotFoundError) as cm:
                    low_alt.load()
            self.assertIn("no GeoTIFF", str(cm.exception))
            for m in ("pipelines.low_alt.locate", "pipelines.low_alt.cfog", "pipelines.low_alt.multicrop", "pipelines.low_alt.rule",
                      "pipelines.low_alt.matchers", "map_prep.sat_tiles", "retrieval.configa_dinov2_embed", "retrieval.samf_embed",
                      "retrieval.whiten", "uav_prep.prep_v2", "uav_prep.uav_query"):
                self.assertIn(m, sys.modules, m)
            prep = sys.modules["uav_prep.prep_v2"]
            c = json.loads((PKG / "constants.json").read_text())
            self.assertEqual(c["prep"]["GEOLOC_PREP"], "v2")
            self.assertTrue(prep.ON and prep.THERMAL and prep.MADCOW)
            self.assertEqual(prep.WALLIS, "match")
            self.assertEqual(prep.CACHE, "")                                  # serve is read-only: no frame cache
            self.assertNotIn("GEOLOC_PREP_CACHE", os.environ)
            self.assertFalse(prep.DEM_ON)

    def test_a_dem_in_models_never_switches_the_height_gate_on(self):
        """The DEM tile belongs to the high-altitude pipeline: low-alt must stay DEM-off even when /data/models/dem has one."""
        with isolated(), tempfile.TemporaryDirectory() as tmp:
            os.makedirs(tmp + "/models/dem")
            open(tmp + "/models/dem/tile.tif", "wb").close()
            os.environ["GEOLOC_PREP_DEM"] = tmp + "/models/dem"             # even a stray setting must be dropped by load()
            with mock.patch.object(config, "MODELS", tmp + "/models"), mock.patch.object(config, "PREPROCESS", tmp + "/pre"), \
                    mock.patch.object(config, "MAP", tmp + "/map"):
                low_alt = importlib.import_module("pipelines.low_alt")
                with self.assertRaises(FileNotFoundError):
                    low_alt.load()
            self.assertNotIn("GEOLOC_PREP_DEM", os.environ)
            self.assertFalse(sys.modules["uav_prep.prep_v2"].DEM_ON)

    def test_matcher_registry_loads_the_constant_by_name(self):
        with isolated():
            m = importlib.import_module("pipelines.low_alt.matchers")
            c = json.loads((PKG / "constants.json").read_text())
            mod = importlib.import_module(f"{m.__name__}.{c['x3']['matcher']}")
            self.assertTrue(hasattr(mod, "Matcher"))

    def test_a_load_failure_propagates_and_only_that_band_degrades(self):
        with isolated(), mock.patch.object(config, "MAP", "/nonexistent/none"):
            low_alt = importlib.import_module("pipelines.low_alt")
            locate = importlib.import_module("pipelines.low_alt.locate")
            with mock.patch.object(locate.Localizer, "load", side_effect=RuntimeError("no weights")):
                with self.assertRaises(RuntimeError):
                    low_alt.load()
                with contextlib.redirect_stderr(stdio.StringIO()):
                    loaded = importlib.import_module("common.pipelines").load_pipelines()
            self.assertEqual(loaded, {"low": None, "high": None})
            out = stdio.StringIO()
            row = "a.png,26.1,72.2,100,0,0,0,500,500,160,128\n"
            with contextlib.redirect_stderr(stdio.StringIO()):
                run.serve(loaded, stdio.StringIO(HEADER + row), out)
            self.assertEqual(out.getvalue().splitlines(), ["RESULT,a.png,no_match,,,"])


class Dispatch(unittest.TestCase):
    def serve(self, alt):
        calls = []

        def localize_one(self_, image_path, meta, max_seconds=None):
            calls.append((image_path, meta["filename"], meta["alt"]))
            return Fix(26.5, 72.5, 0.9)

        with isolated():
            locate = importlib.import_module("pipelines.low_alt.locate")
            with mock.patch.object(locate.Localizer, "load", lambda self_: self_), \
                    mock.patch.object(locate.Localizer, "localize_one", localize_one):
                with contextlib.redirect_stderr(stdio.StringIO()):
                    loaded = importlib.import_module("common.pipelines").load_pipelines()     # real registry, real low_alt.load()
                self.assertIsInstance(loaded["low"], locate.Localizer)
                self.assertIsNone(loaded["high"])
                out = stdio.StringIO()
                run.serve(loaded, stdio.StringIO(HEADER + f"a.png,26.1,72.2,{alt},0,0,0,500,500,160,128\n"), out)
        return out.getvalue().splitlines(), calls

    def test_999_9_goes_to_the_low_altitude_pipeline(self):
        out, calls = self.serve("999.9")
        self.assertEqual(out, ["RESULT,a.png,match,26.50000000,72.50000000,0.900"])
        self.assertEqual(calls, [(os.path.join(config.IMAGES, "a.png"), "a.png", 999.9)])

    def test_1000_does_not(self):
        out, calls = self.serve("1000")
        self.assertEqual(out, ["RESULT,a.png,no_match,,,"])
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
