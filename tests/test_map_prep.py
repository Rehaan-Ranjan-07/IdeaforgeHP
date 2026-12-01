"""code/map_prep and code/preprocess: static import rules, the driver's commands and paths with a fake runner, resume, and that
preprocessing never touches /data/dataset. Stdlib only: no GPU, no torch, no rasterio, no weights, no map.

Run: python3 -m unittest discover tests
"""
import ast
import importlib.machinery
import importlib.util
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parent.parent / "code"
MAP_PREP = CODE / "map_prep"
LOCAL = {p.name for p in CODE.iterdir() if p.is_dir() and (p / "__init__.py").exists()}
THIRD_PARTY_OK = {"numpy", "rasterio", "torch", "cv2"}     # cv2: common.serve_support and map_prep/highalt_base_map.py
# modules that must stay light at import time (heavy libraries are imported inside their functions)
LIGHT = ("sat_tiles.py", "gpu_prep.py")
SCRIPTS = ("q00_pyramid.py", "q02_tiles.py", "learn_whiten.py", "run_with_configA.py")


def module_files():
    return sorted(MAP_PREP.glob("*.py")) + [CODE / "retrieval" / "retrieval_model.py"]


def top_names(tree):
    out = []
    for n in tree.body:
        if isinstance(n, ast.Import):
            out += [a.name.split(".")[0] for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            out.append(n.module.split(".")[0])
    return out


def load_driver(data_root):
    """Import code/preprocess (no .py suffix) with GEOLOC_DATA_ROOT pointing at a temp dir. cv2 and numpy are stubbed when absent
    (common.serve_support imports them at the top; the driver never calls them)."""
    stubs = {m: types.ModuleType(m) for m in ("cv2", "numpy") if importlib.util.find_spec(m) is None}
    saved = {k: sys.modules.get(k) for k in ("common", "common.config", "common.serve_support", *stubs)}
    for k in ("common", "common.config", "common.serve_support"):
        sys.modules.pop(k, None)
    sys.modules.update(stubs)
    sys.path.insert(0, str(CODE))
    try:
        with mock.patch.dict(os.environ, {"GEOLOC_DATA_ROOT": str(data_root)}):
            loader = importlib.machinery.SourceFileLoader("preprocess_under_test", str(CODE / "preprocess"))
            mod = types.ModuleType(loader.name)
            mod.__file__ = str(CODE / "preprocess")
            loader.exec_module(mod)
    finally:
        sys.path.remove(str(CODE))
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return mod


class StaticRules(unittest.TestCase):
    def test_init_exists(self):
        self.assertTrue((MAP_PREP / "__init__.py").exists())

    def test_local_imports_resolve(self):
        for f in module_files() + [CODE / "preprocess"]:
            tree = ast.parse(f.read_text(), str(f))
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom):
                    with self.subTest(file=f.name, line=n.lineno):
                        self.assertEqual(n.level, 0, "relative import")
                        if n.module.split(".")[0] in LOCAL:
                            p = CODE.joinpath(*n.module.split("."))
                            self.assertTrue(p.with_suffix(".py").exists() or (p / "__init__.py").exists(), n.module)
                            if (p / "__init__.py").is_dir() or p.is_dir():
                                for a in n.names:
                                    self.assertTrue((p / (a.name + ".py")).exists() or a.name in (p / "__init__.py").read_text(),
                                                    f"{n.module}.{a.name}")

    def test_third_party_is_the_expected_set(self):
        seen = set()
        for f in module_files() + [CODE / "preprocess"]:
            for n in ast.walk(ast.parse(f.read_text(), str(f))):
                mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                       [n.module] if isinstance(n, ast.ImportFrom) and n.module else []
                for m in mods:
                    top = m.split(".")[0]
                    if top not in sys.stdlib_module_names and top not in LOCAL:
                        seen.add(top)
        # cv2 via common.serve_support (which the driver imports) and highalt_base_map.py
        self.assertLessEqual(seen, THIRD_PARTY_OK, seen)

    def test_sat_tiles_and_gpu_prep_stay_light(self):
        for name in LIGHT:
            tree = ast.parse((MAP_PREP / name).read_text())
            self.assertFalse({"torch", "cv2", "rasterio"} & set(top_names(tree)), name)

    def test_no_name_clash_with_common(self):
        self.assertFalse((MAP_PREP / "common.py").exists())
        self.assertTrue((MAP_PREP / "paths.py").exists())

    def test_dropped_validation_scripts_stay_out(self):
        for name in ("q01_queries.py", "q03_eval.py"):
            self.assertFalse((MAP_PREP / name).exists(), name)

    def test_whole_map_only_and_no_dataset_access(self):
        text = (CODE / "preprocess").read_text()
        self.assertIn('"--whole-map"', text)
        for banned in ("--needed", "--reuse", "DATASET", "IMAGES", "/data/dataset", "dataset/images", "metadata.csv", "SAMF_EVAL_META"):
            self.assertNotIn(banned, text)
        for name in ("q00_pyramid.py", "q02_tiles.py"):
            tree = ast.parse((MAP_PREP / name).read_text())
            for n in tree.body:
                if isinstance(n, ast.ImportFrom) and n.module == "map_prep.paths":
                    imported = {a.name for a in n.names}
                    self.assertFalse({"IMAGES", "truth", "META", "DATA"} & imported, name)
        for f in [CODE / "preprocess", MAP_PREP / "sat_tiles.py", MAP_PREP / "gpu_prep.py", MAP_PREP / "learn_whiten.py"]:
            self.assertIsNone(re.search(r"config\.(DATASET|IMAGES)", f.read_text()), f.name)

    def test_driver_is_executable_and_scripts_are_run_as_modules(self):
        self.assertTrue(os.access(CODE / "preprocess", os.X_OK))
        text = (CODE / "preprocess").read_text()
        self.assertNotIn("mapprep", text)
        for mod in ("map_prep.q00_pyramid", "map_prep.q02_tiles", "map_prep.run_with_configA", "map_prep.learn_whiten"):
            self.assertIn(mod, text)

    def test_resume_is_in_the_step_scripts(self):
        self.assertIn("already there, skipped", (MAP_PREP / "q02_tiles.py").read_text())
        self.assertIn(".done", (MAP_PREP / "q00_pyramid.py").read_text())


class Driver(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "map" / "scene1").mkdir(parents=True)
        (self.root / "map" / "scene1" / "BAND.tif").write_bytes(b"x")
        (self.root / "dataset").mkdir()
        self.calls = []
        self.mod = load_driver(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def fake_run(self, fail_at=None):
        mod = self.mod

        def run(cmd, env=None, cwd=None, stdout=None, stderr=None):
            self.calls.append((list(cmd), dict(env), cwd))
            out = Path(env["SAMF_EVAL_OUT"])
            if "map_prep.q02_tiles" in cmd:
                (out / "tiles").mkdir(parents=True, exist_ok=True)
                (out / "tiles" / "L00.npz").write_bytes(b"")
            rc = 3 if fail_at is not None and len(self.calls) == fail_at else 0
            return types.SimpleNamespace(returncode=rc)
        return mock.patch.object(mod.subprocess, "run", run)

    def run_main(self, **kw):
        env = {"GEOLOC_X": "1", "SAMF_X": "1", "NETVLAD_X": "1", "KEEP_ME": "1"}
        with open(os.devnull, "w") as null, mock.patch.dict(os.environ, env), self.fake_run(**kw), \
                mock.patch.object(self.mod.sys, "stderr", null):
            return self.mod.main()

    def test_commands_paths_and_environment(self):
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(len(self.calls), 5)
        mods = [c[0][1:3] for c in self.calls]
        self.assertEqual(mods, [["-m", "map_prep.q00_pyramid"], ["-m", "map_prep.q02_tiles"],
                                ["-m", "map_prep.run_with_configA"], ["-m", "map_prep.learn_whiten"],
                                ["-m", "map_prep.highalt_prep"]])
        self.assertEqual(self.calls[2][0][3], "q02_tiles.py")
        pre = str(self.root / "preprocess")
        for cmd, env, cwd in self.calls:
            self.assertEqual(cwd, str(CODE))
            self.assertEqual(env["SAMF_EVAL_MAP_DIR"], str(self.root / "map"))
            self.assertEqual(env["SAMF_EVAL_MODELS"], str(self.root / "models" / "samf"))
            self.assertEqual(env["GEOLOC_CONFIGA_CKPT"], str(self.root / "models" / "configA" / "ckpt_best.pth"))
            self.assertEqual(env["TORCH_HOME"], str(self.root / "models" / "torch"))
            self.assertEqual(env["SAMF_EVAL_PYRAMID_DIR"], pre + "/pyramid")
            self.assertTrue(env["SAMF_EVAL_OUT"].startswith(pre))
            self.assertEqual((env["HF_HUB_OFFLINE"], env["TRANSFORMERS_OFFLINE"]), ("1", "1"))
            self.assertNotIn("GEOLOC_X", env)
            self.assertNotIn("SAMF_X", env)
            self.assertNotIn("NETVLAD_X", env)
            self.assertEqual(env["KEEP_ME"], "1")
            self.assertNotIn("SAMF_EVAL_META", env)
            self.assertNotIn("SAMF_EVAL_IMAGES", env)
            self.assertNotIn("SAMF_EVAL_DATA", env)
        for cmd in (self.calls[1][0], self.calls[2][0]):
            self.assertIn("--whole-map", cmd)
            self.assertNotIn("--needed", cmd)
            self.assertNotIn("--reuse", cmd)
        self.assertEqual(self.calls[3][0][-1], pre + "/whiten")
        self.assertEqual(self.calls[1][1]["SAMF_EVAL_OUT"], pre + "/samf")
        self.assertEqual(self.calls[2][1]["SAMF_EVAL_OUT"], pre + "/cfga")
        self.assertEqual(self.calls[4][0][3:], [])                       # no arguments: the high-altitude step reads /data via common.config
        self.assertEqual(self.calls[4][1]["SAMF_EVAL_OUT"], pre + "/highalt")
        self.assertEqual(self.calls[4][1]["GEOLOC_DATA_ROOT"], str(self.root))
        self.assertNotIn("GEOLOC_DATA_ROOT", self.calls[0][1])           # the low-altitude steps get exactly the environment they always had

    def test_writes_only_under_preprocess_and_never_reads_dataset(self):
        opened = []
        real_open = open

        def spy(path, *a, **k):
            opened.append(str(path))
            return real_open(path, *a, **k)
        with mock.patch("builtins.open", spy):
            self.run_main()
        self.assertFalse([p for p in opened if str(self.root / "dataset") in p])
        top = sorted(p.name for p in self.root.iterdir())
        self.assertEqual(top, ["dataset", "map", "preprocess"])
        self.assertEqual(list((self.root / "dataset").iterdir()), [])
        pre = sorted(p.name for p in (self.root / "preprocess").iterdir())
        self.assertEqual(pre, ["cfga", "highalt", "map_manifest.json", "preprocess.log", "samf", "whiten"])

    def test_log_and_manifest(self):
        self.run_main()
        log = (self.root / "preprocess" / "preprocess.log").read_text()
        for label in ("[pyramid] start", "[tiles SAMF] done", "[tiles Config A] done", "[whitening] done", "[high-altitude map] done",
                      "preprocess done"):
            self.assertIn(label, log)
        import json
        man = json.loads((self.root / "preprocess" / "map_manifest.json").read_text())
        self.assertEqual(man["map_files"], [os.path.join("scene1", "BAND.tif")])
        self.assertEqual(man["levels"], 1)
        self.assertEqual(set(man["seconds"]), {"pyramid", "tiles_samf", "tiles_cfga", "whiten", "highalt_map"})

    def test_deterministic_commands_and_resume_rerun(self):
        self.run_main()
        first = [c[0] for c in self.calls]
        self.calls.clear()
        self.run_main()                      # a re-run issues the same steps; the step scripts skip finished work
        self.assertEqual(first, [c[0] for c in self.calls])

    def test_failed_step_stops_the_run(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_main(fail_at=2)
        self.assertIn("failed with exit code 3", str(cm.exception))
        self.assertEqual(len(self.calls), 2)
        self.assertFalse((self.root / "preprocess" / "map_manifest.json").exists())
        self.assertIn("FAILED rc=3", (self.root / "preprocess" / "preprocess.log").read_text())

    def test_empty_map_is_refused(self):
        (self.root / "map" / "scene1" / "BAND.tif").unlink()
        with self.assertRaises(SystemExit) as cm:
            self.run_main()
        self.assertIn("no GeoTIFF", str(cm.exception))
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
