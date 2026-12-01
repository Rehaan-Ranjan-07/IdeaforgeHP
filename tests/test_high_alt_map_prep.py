"""The high-altitude map preparation (code/map_prep/highalt_*.py): static rules, and a run on tiny synthetic maps (needs numpy, opencv and
rasterio; skipped without them). It runs under `python3 -m unittest discover tests` and under pytest.
"""
import ast
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(CODE))
MAP_PREP = CODE / "map_prep"
FILES = sorted(MAP_PREP.glob("highalt_*.py"))

HAVE = all(importlib.util.find_spec(m) is not None for m in ("numpy", "cv2", "rasterio"))


class Static(unittest.TestCase):
    def test_the_files_exist_beside_the_low_altitude_ones(self):
        names = {f.name for f in FILES}
        self.assertEqual(names, {"highalt_bands.py", "highalt_base_map.py", "highalt_map_cache.py", "highalt_prep.py"})
        for low in ("q00_pyramid.py", "q02_tiles.py", "learn_whiten.py", "run_with_configA.py", "paths.py"):
            self.assertTrue((MAP_PREP / low).exists(), low)

    def test_local_imports_resolve(self):
        local = {p.name for p in CODE.iterdir() if p.is_dir() and (p / "__init__.py").exists()}
        for f in FILES:
            for n in ast.walk(ast.parse(f.read_text())):
                if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module.split(".")[0] in local:
                    p = CODE.joinpath(*n.module.split("."))
                    with self.subTest(file=f.name, module=n.module):
                        self.assertTrue(p.with_suffix(".py").exists() or (p / "__init__.py").exists())
                        for a in n.names:
                            if p.is_dir():
                                self.assertTrue((p / (a.name + ".py")).exists() or a.name in (p / "__init__.py").read_text()
                                                or a.name in (p / "config.py").read_text(), f"{n.module}.{a.name}")

    def test_no_network_no_dataset_no_low_altitude_state(self):
        for f in FILES:
            text = f.read_text()
            for banned in ("urllib", "requests", "socket", "http.client", "/data/dataset", "config.DATASET", "config.IMAGES", "lat_gtruth",
                           "SAMF_EVAL", "map_prep.paths"):
                self.assertNotIn(banned, text, f"{f.name}: {banned}")

    def test_every_output_path_is_below_the_preprocess_folder(self):
        """The only places the step writes are built from config.PREPROCESS (cache folder, base folder, maps.json): no path from /data/map."""
        for name in ("highalt_map_cache.py", "highalt_base_map.py", "highalt_prep.py"):
            text = (MAP_PREP / name).read_text()
            self.assertIn("config.PREPROCESS", text, name)
            self.assertNotIn("config.MAP, ", text.replace('relative_to(config.MAP)', ''), name)

    def test_the_driver_runs_the_step_last_without_arguments(self):
        text = (CODE / "preprocess").read_text()
        self.assertIn('[py, "-m", "map_prep.highalt_prep"]', text)
        self.assertGreater(text.index("map_prep.highalt_prep"), text.index("map_prep.learn_whiten"))


@unittest.skipUnless(HAVE, "needs numpy, opencv and rasterio")
class EndToEnd(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
        from common import config
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "data"
        (self.root / "map" / "sceneA").mkdir(parents=True)
        (self.root / "map" / "sceneB").mkdir(parents=True)
        rng = np.random.default_rng(3)

        def write(path, n, res, x0):
            img = rng.integers(1, 2000, (n, n), dtype=np.uint16)
            with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="uint16", crs="EPSG:32643",
                               transform=from_origin(x0, 2120000.0, res, res), nodata=0) as d:
                d.write(img, 1)
        write(self.root / "map" / "sceneA" / "BAND.tif", 256, 0.28, 300000.0)      # finer than 0.56 m: gets a base copy
        write(self.root / "map" / "sceneB" / "BAND.tif", 192, 0.56, 300100.0)      # not finer: used as it is (same file name, other folder)
        self.patches = [mock.patch.object(config, n, v) for n, v in (
            ("DATA_ROOT", str(self.root)), ("MAP", str(self.root / "map")), ("PREPROCESS", str(self.root / "preprocess")))]
        for p in self.patches:
            p.start()
        from map_prep import highalt_prep
        self.hp = highalt_prep
        self.cuda = os.environ.get("CUDA_VISIBLE_DEVICES")

    def tearDown(self):
        for p in self.patches:
            p.stop()
        if self.cuda is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        self.tmp.cleanup()

    def run_step(self, *argv):
        with open(os.devnull, "w") as null, mock.patch.object(sys, "stdout", null):
            return self.hp.main(list(argv))

    def tree(self, sub):
        base = self.root / sub
        return sorted(str(p.relative_to(base)) for p in base.rglob("*") if p.is_file())

    def test_layout_manifest_and_nothing_written_outside_highalt(self):
        before = self.tree("map")
        self.assertEqual(self.run_step(), 0)
        self.assertEqual(self.tree("map"), before)                                   # the map folder is never written
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["map", "preprocess"])
        self.assertEqual([p.name for p in (self.root / "preprocess").iterdir()], ["highalt"])
        files = self.tree("preprocess/highalt")
        self.assertIn("maps.json", files)
        self.assertIn("base/sceneA_BAND.base.tif", files)
        self.assertNotIn("base/sceneB_BAND.base.tif", files)
        for stem in ("sceneA_BAND.base", "sceneB_BAND"):
            self.assertIn(f"map_cache/{stem}.cache.json", files)
            for k in (2, 4, 8):
                self.assertIn(f"map_cache/{stem}.x{k}.tif", files)
        self.assertFalse([f for f in files if f.endswith((".part", ".tmp"))])
        man = json.loads((self.root / "preprocess" / "highalt" / "maps.json").read_text())
        self.assertEqual([m["source"] for m in man["maps"]], ["sceneA/BAND.tif", "sceneB/BAND.tif"])
        self.assertEqual(self.hp.used_maps(), [str(self.root / "preprocess" / "highalt" / "base" / "sceneA_BAND.base.tif"),
                                               str(self.root / "map" / "sceneB" / "BAND.tif")])

    def test_resume_skips_finished_work_and_verify_catches_damage(self):
        self.run_step()
        cache_dir = self.root / "preprocess" / "highalt" / "map_cache"
        stamp = {p.name: p.stat().st_mtime_ns for p in cache_dir.iterdir()}
        base_stamp = (self.root / "preprocess" / "highalt" / "base" / "sceneA_BAND.base.tif").stat().st_mtime_ns
        self.run_step()
        self.assertEqual({p.name: p.stat().st_mtime_ns for p in cache_dir.iterdir()}, stamp)     # nothing rebuilt
        self.assertEqual((self.root / "preprocess" / "highalt" / "base" / "sceneA_BAND.base.tif").stat().st_mtime_ns, base_stamp)
        self.assertEqual(self.run_step("--verify"), 0)
        victim = cache_dir / "sceneB_BAND.x4.tif"
        victim.write_bytes(victim.read_bytes() + b"x")
        from map_prep import highalt_map_cache as cache
        with self.assertRaises(cache.CacheError):
            self.run_step("--verify")
        self.run_step()                                                                           # a normal run repairs it
        self.assertEqual(self.run_step("--verify"), 0)

    def test_an_interrupted_run_is_not_taken_for_a_finished_one(self):
        self.run_step()
        hi = self.root / "preprocess" / "highalt"
        (hi / "base" / "sceneA_BAND.base.tif").unlink()
        (hi / "base" / "sceneA_BAND.base.tif.part").write_bytes(b"half")                          # what a killed run leaves
        (hi / "map_cache" / "sceneB_BAND.cache.json").unlink()                                    # a build that never reached its manifest
        self.run_step()
        self.assertFalse((hi / "base" / "sceneA_BAND.base.tif.part").exists())
        self.assertEqual(self.run_step("--verify"), 0)

    def test_no_map_is_refused(self):
        for p in (self.root / "map").rglob("*.tif"):
            p.unlink()
        with self.assertRaises(SystemExit):
            self.run_step()


if __name__ == "__main__":
    unittest.main()
