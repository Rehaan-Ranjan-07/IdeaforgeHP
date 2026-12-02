"""code/pipelines/low_alt_blocks (the SAMF-D1 + Config A / CFOG block-evidence pipeline): static import rules, settings pinned to the
research branch, the low-band switch, and code/preprocess with the switch on. Stdlib only, no GPU, no torch, no weights.

Run: python3 -m unittest discover tests
"""
import ast
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
PKG = CODE / "pipelines" / "low_alt_blocks"
VENDOR = PKG / "samf_cfog"
sys.path.insert(0, str(HERE))
import test_map_prep as map_prep_tests      # noqa: E402  (the module, not its classes: their tests must not run twice)

# top-level package names of the research layout. The high-altitude pipeline imports its own top-level ppt / tirpp from
# third_party/newprep in the same process, so a bare `import ppt` here would get the wrong module (or shadow theirs).
# (swin_model is left out: only the SAMF-Swin embedder imports it, which this pipeline does not use and which is not vendored)
BARE = {"pipeline", "prep", "ppt", "tirpp", "geoloc", "model", "parser"}

# scripts/final_pipeline.py `config` on the research branch (config/cfg_final.template.json without its path placeholders)
RESEARCH_PIPE = {
    "radius_m": 5000.0, "device": "cuda", "batch": 64, "prep_mode": "madcow", "wallis": True, "budget_after_prep": True,
    "retrieval_models": ["d1", "configa"], "fusion": "avgraw", "whiten_dim": 1024, "whiten_sample": 40000, "time_budget_s": 8.5,
    "block_grid": 5, "derived_eps": 1.0 / 3.0, "log_all_crops": False, "max_checks": 50, "pool_mult": 1.0, "check_margin_frac": 0.4,
    "check_rot_range": 12.0, "check_scale_range": 0.12, "check_tol_px": 3.0, "check_search": "climb",
}


def py_files():
    return sorted(PKG.rglob("*.py"))


def exists(mod):
    p = CODE.joinpath(*mod.split("."))
    return p.with_suffix(".py").exists() or (p / "__init__.py").exists()


class StaticImports(unittest.TestCase):
    def test_every_file_parses(self):
        for f in py_files():
            with self.subTest(file=str(f.relative_to(PKG))):
                ast.parse(f.read_text(), str(f))

    def test_no_bare_research_package_imports(self):
        for f in py_files():
            for n in ast.walk(ast.parse(f.read_text())):
                names = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                    [n.module] if isinstance(n, ast.ImportFrom) and not n.level and n.module else []
                for m in names:
                    with self.subTest(file=str(f.relative_to(PKG)), line=n.lineno):
                        self.assertNotIn(m.split(".")[0], BARE, m)

    def test_qualified_and_relative_imports_resolve(self):
        # three relative imports of tirpp point at optional modules that were never vendored (here or in third_party/newprep/tirpp, whose
        # enhance.py and geometry.py are the same files); they sit on code paths this pipeline does not take (masked CLAHE, the Carroll and
        # RecDiffusion warpers)
        optional = {("tirpp/enhance.py", "denoise"), ("tirpp/geometry.py", "carroll"), ("tirpp/geometry.py", "recdiffusion")}
        for f in py_files():
            rel = str(f.relative_to(VENDOR)) if VENDOR in f.parents else str(f.relative_to(PKG))
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.ImportFrom) and n.level:
                    base = f.parent
                    for _ in range(n.level - 1):
                        base = base.parent
                    mod = ".".join(base.relative_to(CODE).parts + ((n.module,) if n.module else ()))
                    if (rel, n.module) in optional:
                        continue
                    with self.subTest(file=rel, line=n.lineno):
                        self.assertTrue(exists(mod), mod)
                elif isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("pipelines."):
                    with self.subTest(file=rel, line=n.lineno):
                        self.assertTrue(exists(n.module) or exists(n.module.rsplit(".", 1)[0]), n.module)
                elif isinstance(n, ast.Import):
                    for a in n.names:
                        if a.name.startswith("pipelines."):
                            with self.subTest(file=rel, line=n.lineno):
                                self.assertTrue(exists(a.name), a.name)

    def test_nothing_puts_a_research_folder_on_sys_path(self):
        # prep_index.py puts code/ itself on sys.path (as code/preprocess does); embedders.py only for the SAMF-Swin embedder, which this
        # pipeline does not use and whose code is not vendored
        found = {str(f.relative_to(PKG)) for f in py_files() if "sys.path.insert(" in f.read_text()}
        self.assertEqual(found, {"prep_index.py", "samf_cfog/pipeline/embedders.py"})

    def test_package_holds_only_code_and_settings(self):
        stray = [str(p.relative_to(PKG)) for p in PKG.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                 and p.suffix not in (".py", ".json", ".md")]
        self.assertEqual(stray, [])

    def test_torch_hub_names_the_branch(self):
        # without ":main" torch.hub asks github.com for the default branch on every load (no network during the evaluation)
        src = (VENDOR / "pipeline" / "embedders.py").read_text()
        self.assertNotIn('torch.hub.load("facebookresearch/dinov2",', src)
        self.assertEqual(src.count('torch.hub.load("facebookresearch/dinov2:main",'), 2)


class Settings(unittest.TestCase):
    def setUp(self):
        self.c = json.loads((PKG / "constants.json").read_text())

    def test_pipeline_settings_are_the_research_ones(self):
        self.assertEqual(self.c["pipe"], RESEARCH_PIPE)

    def test_model_files_and_folders(self):
        self.assertEqual(self.c["models"]["samf_ckpt"], "samf/best_model.pth")                     # D1, beside low_alt's samf_best_model.pth
        self.assertEqual(self.c["models"]["configa_ckpt"], "configA/ckpt_best.pth")              # the same file pipelines/low_alt loads
        self.assertEqual(self.c["models"]["restormer_ckpt"], "thermal/restormer_thermal_merged.pth")
        self.assertEqual(set(self.c["preprocess"]["index"]), {"d1", "configa"})
        self.assertEqual(self.c["preprocess"]["max_size_m"], 640.0)                                # final_pipeline.py index default
        self.assertEqual(self.c["preprocess"]["overviews"], [2, 4, 8, 16, 32, 64])                # the research prep/overviews.py LEVELS
        self.assertTrue(0.05 <= self.c["preprocess"]["gpu_duty"] <= 1.0)                         # pacing: time only, never an embedding
        for d in list(self.c["preprocess"]["index"].values()) + list(self.c["preprocess"]["index_raw"].values()):
            self.assertTrue(d.startswith(self.c["preprocess"]["dir"] + "/"), d)


def low_band(value):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GEOLOC_")}
    if value is not None:
        env["GEOLOC_LOW_ALT_PIPELINE"] = value
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from common import pipelines as reg; import pipelines.low_alt_blocks; "
            "heavy = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'cv2', 'numpy', 'rasterio')); "
            "print(reg.BANDS['low'], reg.BANDS['high'], heavy)")
    return subprocess.run([sys.executable, "-c", code, str(CODE)], env=env, capture_output=True, text=True, check=True).stdout.strip()


class Switch(unittest.TestCase):
    def test_default_is_the_frozen_pipeline(self):
        self.assertEqual(low_band(None), "pipelines.low_alt pipelines.high_alt []")

    def test_switch_selects_this_package_and_importing_it_is_light(self):
        self.assertEqual(low_band("low_alt_blocks"), "pipelines.low_alt_blocks pipelines.high_alt []")

    def test_package_exposes_load(self):
        tree = ast.parse((PKG / "__init__.py").read_text())
        self.assertIn("load", {n.name for n in tree.body if isinstance(n, ast.FunctionDef)})
        self.assertFalse([n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))])     # heavy code only inside load()


class PreprocessWithTheSwitch(unittest.TestCase):
    def test_runs_only_its_index_step_then_high_altitude(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "map" / "scene1").mkdir(parents=True)
            (root / "map" / "scene1" / "BAND.tif").write_bytes(b"x")
            mod = map_prep_tests.load_driver(root)
            calls = []

            def run(cmd, env=None, cwd=None, stdout=None, stderr=None):
                calls.append((list(cmd), dict(env), cwd))
                return types.SimpleNamespace(returncode=0)
            with open(os.devnull, "w") as null, mock.patch.object(mod.subprocess, "run", run), \
                    mock.patch.object(mod.config, "LOW_ALT_PIPELINE", "low_alt_blocks"), mock.patch.object(mod.sys, "stderr", null):
                self.assertEqual(mod.main(), 0)
            self.assertEqual([c[0][1:] for c in calls], [["-m", "pipelines.low_alt_blocks.prep_index"], ["-m", "map_prep.highalt_prep"]])
            self.assertEqual(calls[0][1]["GEOLOC_DATA_ROOT"], str(root))
            self.assertEqual(calls[0][1]["TORCH_HOME"], str(root / "models" / "torch"))
            self.assertEqual((calls[0][1]["HF_HUB_OFFLINE"], calls[0][1]["TRANSFORMERS_OFFLINE"]), ("1", "1"))
            self.assertEqual(calls[0][2], str(CODE))
            man = json.loads((root / "preprocess" / "map_manifest.json").read_text())
            self.assertEqual(man["low_alt_pipeline"], "low_alt_blocks")
            self.assertEqual(set(man["seconds"]), {"low_alt_blocks", "highalt_map"})
            self.assertEqual(man["levels"], 0)


if __name__ == "__main__":
    unittest.main()
