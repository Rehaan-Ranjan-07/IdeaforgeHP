"""code/retrieval and code/uav_prep: static import rules and import-time safety. Stdlib only, no GPU, no torch, no weights.

Run: python3 -m unittest discover tests
"""
import ast
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent / "code"
PACKAGES = ("retrieval", "uav_prep")
HEAVY = {"torch", "cv2", "rasterio", "peft", "transformers", "faiss", "einops", "scipy", "pandas", "PIL"}
# third-party packages the two packages may import at all (inside functions)
ALLOWED_THIRD_PARTY = {"numpy"} | HEAVY - {"scipy", "pandas", "PIL"}
# modules the code imports after putting a vendored folder on sys.path (the same folders it inserts)
_TP = CODE / "third_party"
VENDORED_ROOTS = [_TP / "uav_pipeline" / "pipeline", _TP / "samf", _TP / "newprep", _TP / "newprep" / "thermal",
                  _TP / "newprep" / "dem"]
VENDORED = {(q.stem if q.is_file() else q.name) for r in VENDORED_ROOTS if r.is_dir()
            for q in r.iterdir() if q.suffix == ".py" or q.is_dir()}
LOCAL = {p.name for p in CODE.iterdir() if p.is_dir() and (p / "__init__.py").exists()}


def sources():
    for pkg in PACKAGES:
        for f in sorted((CODE / pkg).glob("*.py")):
            yield f, ast.parse(f.read_text(), str(f))


def imported(tree, top_level_only):
    nodes = tree.body if top_level_only else list(ast.walk(tree))
    for n in nodes:
        if isinstance(n, ast.Import):
            for a in n.names:
                yield a.name.split(".")[0], n
        elif isinstance(n, ast.ImportFrom):
            yield ("." if n.level else n.module.split(".")[0]), n


class StaticImports(unittest.TestCase):
    def test_every_import_resolves(self):
        stdlib = set(sys.stdlib_module_names)
        for f, tree in sources():
            for name, node in imported(tree, False):
                with self.subTest(file=f.name, line=node.lineno, name=name):
                    self.assertNotEqual(name, ".", "relative import: use common/retrieval absolute imports")
                    self.assertTrue(name in stdlib or name in LOCAL or name in VENDORED or name in ALLOWED_THIRD_PARTY, name)

    def test_no_heavy_import_at_module_level(self):
        for f, tree in sources():
            for name, node in imported(tree, True):
                with self.subTest(file=f.name, line=node.lineno):
                    self.assertNotIn(name, HEAVY)

    def test_local_imports_point_at_existing_modules(self):
        for f, tree in sources():
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] in LOCAL:
                    mod = CODE.joinpath(*n.module.split("."))
                    with self.subTest(file=f.name, module=n.module):
                        self.assertTrue(mod.with_suffix(".py").exists() or (mod / "__init__.py").exists())

    def test_third_party_dirs_come_from_config(self):
        for f, _ in sources():
            self.assertNotIn('"third_party"', f.read_text(), f.name)


class ImportTime(unittest.TestCase):
    def run_py(self, code, **env):
        with tempfile.TemporaryDirectory() as cwd:
            e = {k: v for k, v in os.environ.items() if not k.startswith("GEOLOC_")}
            e.update(env, TMPDIR=cwd, PYTHONDONTWRITEBYTECODE="1")
            r = subprocess.run([sys.executable, "-I", "-c", code], cwd=cwd, env=e, capture_output=True, text=True)
            return r, sorted(os.listdir(cwd))

    @unittest.skipUnless(__import__("importlib.util").util.find_spec("numpy"), "numpy not installed")
    def test_import_is_light_and_writes_nothing(self):
        code = (f"import sys; sys.path.insert(0, {str(CODE)!r})\n"
                "import retrieval.whiten, retrieval.samf_embed, retrieval.configa_dinov2_embed\n"
                "import uav_prep.uav_query, uav_prep.prep_v2\n"
                "bad = [m for m in ('torch', 'cv2', 'rasterio', 'peft') if m in sys.modules]\n"
                "print('HEAVY', bad)\n")
        r, left = self.run_py(code)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("HEAVY []", r.stdout)
        self.assertEqual(left, [], "import wrote files")

    @unittest.skipUnless(__import__("importlib.util").util.find_spec("numpy"), "numpy not installed")
    def test_paths_resolve_through_config(self):
        code = (f"import sys; sys.path.insert(0, {str(CODE)!r})\n"
                "from common import config\n"
                "import retrieval.samf_embed as s, uav_prep.uav_query as q, uav_prep.prep_v2 as p\n"
                "print(s.SAMF_DIR == config.THIRD_PARTY + '/samf', q.PIPE == config.THIRD_PARTY + '/uav_pipeline',"
                " p.NEWPREP == config.THIRD_PARTY + '/newprep')\n")
        r, _ = self.run_py(code)
        self.assertEqual(r.stdout.split(), ["True"] * 3, r.stderr)
        for sub in ("samf/parser.py", "uav_pipeline/pipeline", "newprep/nadir.py"):
            self.assertTrue((CODE / "third_party" / sub).exists(), sub)

    @unittest.skipUnless(__import__("importlib.util").util.find_spec("numpy"), "numpy not installed")
    def test_prep_v2_default_is_off(self):
        code = (f"import sys; sys.path.insert(0, {str(CODE)!r})\n"
                "import uav_prep.prep_v2 as p\n"
                "print(p.ON, p.MADCOW, p.THERMAL, p.DEM_ON, p.CACHE == '')\n")
        r, _ = self.run_py(code)
        self.assertEqual(r.stdout.split(), ["False", "False", "False", "False", "True"], r.stderr)

    @unittest.skipUnless(__import__("importlib.util").util.find_spec("numpy"), "numpy not installed")
    def test_prep_v2_rejects_switches_without_v2(self):
        r, _ = self.run_py(f"import sys; sys.path.insert(0, {str(CODE)!r})\nimport uav_prep.prep_v2", GEOLOC_PREP_MADCOW="1")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("silently ignored", r.stderr)

    def test_dropped_experiment_code_stays_out(self):
        for f, _ in sources():
            text = f.read_text()
            self.assertNotIn("thermal_prep_hook", text)
            self.assertNotIn("clahe01", text)
        self.assertFalse((CODE / "uav_prep" / "thermal_prep_hook.py").exists())


if __name__ == "__main__":
    unittest.main()
