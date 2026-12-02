"""code/pipelines/high_alt: settings, import wiring, the Localizer around a stub Locator, dispatch, the `ppt` name collision, per-image rules.

Stdlib only (the heavy modules are stubbed inside the tests, and only here); the collision test also needs numpy. Runs under
`python3 -m unittest discover tests` and under `python -m pytest`.
"""
import ast
import contextlib
import importlib
import importlib.util
import io as stdio
import json
import math
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parent.parent / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
PKG = CODE / "pipelines" / "high_alt"

from common import config  # noqa: E402
from test_low_alt_pipeline import HEADER, isolated, run  # noqa: E402  (the same helpers the low-altitude tests use)

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
CONSTANTS = json.loads((PKG / "constants.json").read_text())


class Settings(unittest.TestCase):
    def test_run_tile_sh_settings(self):
        """--area-radius 5000 --edge-ksize 3 --topk 4 --fine-stage rank1 --map-cache --reject tile --height-temps 10,20,30,40,50
        --preprocess restormer,madcow,demgate --fast all"""
        self.assertEqual(CONSTANTS["run_tile_sh"], dict(
            area_radius_m=5000.0, edge_ksize=3, topk=4, fine_stage="rank1", map_cache=True, reject="tile", height_temps_c=[10, 20, 30, 40, 50],
            preprocess="restormer,madcow,demgate", fast="all"))

    def test_run_frame_defaults(self):
        d = CONSTANTS["run_frame_defaults"]
        self.assertEqual((d["area_pool"], d["search_m"]), (2, 70.0))
        self.assertTrue(all(d[k] in (None, False) for k in ("map_offset_ne", "reject_thr", "reject_skip_fine", "no_fine", "coarse_only")))
        self.assertFalse(any(k.startswith("fallback") for k in d))          # the package has no fallback to coarse ranks 2..4

    def test_the_dem_is_this_pipelines_own_setting(self):
        self.assertEqual(CONSTANTS["serve"]["dem_folder"], "dem")
        text = "\n".join(f.read_text() for f in PKG.glob("*.py"))
        self.assertNotIn("GEOLOC_PREP_DEM", text.replace("never reads or sets GEOLOC_PREP_DEM", "").replace("never reads GEOLOC_PREP_DEM", ""))
        self.assertNotIn("prep_v2", "".join(l for l in (PKG / "localizer.py").read_text().splitlines() if not l.lstrip().startswith(("#", '"""'))
                                           ).replace("any prep_v2 state", ""))


    def test_the_coarse_gpu_duty_is_a_share_of_the_time(self):
        """serve.coarse_gpu_duty paces the coarse scoring loop on the GPU (ppt/pace.py). 1.0 = not paced."""
        from pipelines.high_alt.ppt import pace
        duty = float(CONSTANTS["serve"]["coarse_gpu_duty"])
        self.assertTrue(pace.MIN_DUTY <= duty <= 1.0, duty)


class CoarsePacing(unittest.TestCase):
    """ppt/pace.py with a scripted clock: the Pacer only waits and sleeps, by this call's own clock."""

    def pacer(self, duty, on_gpu=True):
        from pipelines.high_alt.ppt.pace import Pacer
        self.now, self.slept, self.syncs = [100.0], [], []

        def sleep(seconds):
            self.slept.append(seconds)
            self.now[0] += seconds
        return Pacer(on_gpu, duty=duty, sync=lambda: self.syncs.append(self.now[0]), clock=lambda: self.now[0], sleep=sleep)

    def work(self, p, seconds):
        self.now[0] += seconds
        p.step()

    def test_half_duty_rests_as_long_as_the_gpu_worked(self):
        p = self.pacer(0.5)
        self.work(p, 0.08)
        self.work(p, 0.02)
        self.assertEqual(len(self.syncs), 2)                               # the queued work is waited for before every rest
        self.assertEqual(len(self.slept), 2)
        self.assertAlmostEqual(self.slept[0], 0.08)
        self.assertAlmostEqual(self.slept[1], 0.02)                        # the rest is not counted as work for the next step

    def test_quarter_duty_rests_three_times_as_long(self):
        p = self.pacer(0.25)
        self.work(p, 0.04)
        self.assertAlmostEqual(self.slept[0], 0.12)

    def test_off_means_no_wait_and_no_sleep(self):
        for p in (self.pacer(1.0), self.pacer(0.5, on_gpu=False)):
            self.work(p, 0.5)
            self.assertEqual((self.syncs, self.slept), ([], []))

    def test_the_module_default_is_not_paced_and_bad_values_are_refused(self):
        from pipelines.high_alt.ppt import pace
        with mock.patch.dict(pace.PACE, {"coarse_gpu_duty": 1.0}):
            self.assertEqual(pace.Pacer(True).rest, 0.0)                   # scripts and tests that never call set_duty: not paced, torch not needed
            self.assertEqual(pace.set_duty(0.5), 0.5)
            self.assertEqual(pace.Pacer(True, sync=lambda: None).rest, 1.0)
            for bad in (0.0, 0.01, 1.5, -1.0, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    pace.set_duty(bad)
            self.assertEqual(pace.PACE["coarse_gpu_duty"], 0.5)            # a refused value changes nothing

    def test_the_paced_code_is_the_coarse_scoring_loop_and_the_map_spectra(self):
        tree = ast.parse((PKG / "ppt" / "search" / "area.py").read_text())
        paced = {f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                 and any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "Pacer" for n in ast.walk(f))}
        self.assertEqual(paced, {"ref_spectra_gpu", "score_map_gpu_t"})


class StaticImports(unittest.TestCase):
    def py_files(self):
        return sorted(PKG.rglob("*.py")) + [CODE / "uav_prep" / "newprep_dem.py"]

    def test_every_import_resolves_to_a_file(self):
        local = {p.name for p in CODE.iterdir() if p.is_dir() and (p / "__init__.py").exists()}
        for f in self.py_files():
            for n in ast.walk(ast.parse(f.read_text(), str(f))):
                if not isinstance(n, ast.ImportFrom):
                    continue
                if n.level:                                                   # relative: from the package of f, n.level - 1 levels up
                    base = f.parent
                    for _ in range(n.level - 1):
                        base = base.parent
                    parts = n.module.split(".") if n.module else []
                    target = base.joinpath(*parts)
                    names = [a.name for a in n.names]
                elif n.module.split(".")[0] in local:
                    target, names = CODE.joinpath(*n.module.split(".")), [a.name for a in n.names]
                else:
                    continue
                with self.subTest(file=str(f.relative_to(CODE)), line=n.lineno):
                    self.assertTrue(target.with_suffix(".py").exists() or (target / "__init__.py").exists(), str(target))
                    if target.is_dir():
                        for a in names:
                            self.assertTrue((target / (a + ".py")).exists() or (target / a).is_dir()
                                            or a in (target / "__init__.py").read_text() or a == "*", f"{target.name}.{a}")

    def test_no_top_level_ppt_import(self):
        """The package is pipelines.high_alt.ppt; nothing may say `import ppt` / `from ppt ...` (that name belongs to third_party/newprep/dem)."""
        for f in self.py_files():
            for n in ast.walk(ast.parse(f.read_text())):
                mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) and not n.level else []
                for m in mods:
                    self.assertNotEqual(m.split(".")[0], "ppt", f"{f.name}: {m}")

    def test_package_init_files_import_nothing_heavy(self):
        for f in (PKG / "__init__.py", PKG / "ppt" / "__init__.py"):
            top = [a.name.split(".")[0] for n in ast.parse(f.read_text()).body if isinstance(n, ast.Import) for a in n.names]
            top += [n.module.split(".")[0] for n in ast.parse(f.read_text()).body if isinstance(n, ast.ImportFrom) and n.module]
            self.assertFalse({"torch", "cv2", "numpy", "rasterio"} & set(top), f)

    def test_the_reused_code_is_not_copied_a_second_time(self):
        for gone in ("restormer_arch.py", "thermal_prep.py", "nadir_invert.py", "tirpp", "weights"):
            self.assertFalse((PKG / "ppt" / "preprocess" / gone).exists(), gone)
        self.assertFalse((PKG / "ppt" / "maps" / "relief.py").exists())
        self.assertFalse(list(PKG.rglob("*.pth")) + list(PKG.rglob("*.npz")))


class PerImageState(unittest.TestCase):
    maxDiff = None
    """A tripwire: the module-level mutable state of ppt was audited (see docs/high_alt); a new one must be looked at before it is added here."""
    AUDITED = {
        "ppt/device.py": {"_DEVICE"},                      # which device torch uses: fixed per process
        "ppt/fast.py": {"ON"},                             # the speed flags: set once at start-up
        "ppt/pace.py": {"PACE"},                           # the coarse search's GPU duty: set once at start-up; it changes time, never an answer
        "ppt/matching/dense.py": {"EDGE", "EDGE_DEFAULT"},   # the CFOG kernel: set once by the Locator constructor (the default is a constant)
        "ppt/matching/descriptors.py": {"_PC_CACHE", "DESCRIPTORS", "MIND_OFFSETS"},   # _PC_CACHE: log-Gabor banks by shape, a pure function of its key
        "ppt/maps/geo.py": {"GEOD"},                       # a geodesic calculator: no state
        "ppt/scoring.py": {"POINT_BANDS"},                 # constants
        "ppt/search/reject.py": {"THRESHOLDS"},
        "ppt/search/area.py": {"_GK"},                     # Gaussian kernels by sigma: a pure function of its key
    }

    def test_module_level_mutable_state_is_the_audited_set(self):
        found = {}
        for f in (PKG / "ppt").rglob("*.py"):
            for n in ast.parse(f.read_text()).body:
                targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) and n.value is not None else []
                val = n.value if targets else None
                mutable = isinstance(val, (ast.Dict, ast.List, ast.Set, ast.DictComp)) or (
                    isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and (val.func.id in ("dict", "list", "set") or val.func.id[0].isupper()))
                if val is not None and (mutable or (isinstance(val, ast.Constant) and val.value is None)):
                    for t in targets:
                        if isinstance(t, ast.Name):
                            found.setdefault(str(f.relative_to(PKG)).replace(os.sep, "/"), set()).add(t.id)
        # constants (UPPER_CASE tuples/dicts such as THRESHOLDS, POINT_BANDS) are not state; only the audited names may be mutable
        found = {rel: {n for n in names if not n.startswith("__")} for rel, names in found.items()}
        found = {rel: names for rel, names in found.items() if names}
        self.assertEqual(found, self.AUDITED)

    def test_nothing_in_the_package_writes_to_disk(self):
        for f in PKG.rglob("*.py"):
            text = f.read_text()
            for banned in ("savez", "to_csv", ".write_text", "np.save", "cv2.imwrite", "os.makedirs", ".mkdir("):
                self.assertNotIn(banned, text, f"{f.name}: {banned}")
            for n in ast.walk(ast.parse(text)):
                if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "open" and len(n.args) > 1:
                    self.assertNotIn("w", ast.literal_eval(n.args[1]) if isinstance(n.args[1], ast.Constant) else "", f.name)


def fake_modules(locator_cls, calls):
    """The heavy modules Localizer.load imports, replaced by stubs that record what they are given."""
    mods = {
        "pipelines.high_alt.ppt.search.locate": types.SimpleNamespace(Locator=locator_cls),
        "pipelines.high_alt.ppt.preprocess": types.SimpleNamespace(
            Preprocessor=lambda steps: FakePreprocessor(calls),
            parse_steps=lambda s: tuple(x for x in s.split(",") if x)),
    }
    return mods


class FakeImage:
    shape = (256, 320)


class FakePreprocessor:
    """The two halves of the pre-processing (restore on the GPU, warp on the CPU); calling it runs both, as the real one does."""

    def __init__(self, calls):
        self.calls = calls

    def restore(self, img):
        self.calls.append("restore")
        return ("restored", img)

    def warp(self, x, raw_shape, m):
        if m.get("yaw") == 666.0:
            raise RuntimeError("warp failed")
        self.calls.append(("pre", dict(m)))
        self.calls.append(("warp", threading.current_thread().name, tuple(raw_shape)))
        return ("warped", x)

    def __call__(self, img, m):
        return self.warp(self.restore(img), img.shape, m)


class FakeLocator:
    kw = None

    def __init__(self, maps, **kw):
        type(self).kw, type(self).maps = kw, maps

    seen = None

    def prepare_coarse(self, shape_hw, m):
        if m.get("pitch") == 666.0:
            raise RuntimeError("no map side")
        return ("map side", tuple(shape_hw), m["lat_sc"])

    def locate(self, img, m, coarse_pre=None):
        type(self).seen = (img, coarse_pre)
        # the answer is a pure function of this row: the same whatever was asked before
        status = "refused" if m["alt"] > 2000 else "ok"
        if m["alt"] < 0:
            raise RuntimeError("boom")
        return dict(status=status, lat=m["lat_sc"] + 0.001, lon=m["lon_sc"], tile_cons=0.75)


class Wiring(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "models").mkdir()
        self.calls = []
        self.cv2 = types.SimpleNamespace(IMREAD_UNCHANGED=-1, imread=lambda p, flag: FakeImage() if "missing" not in p else None)
        mods = fake_modules(FakeLocator, self.calls)
        mods["map_prep.highalt_prep"] = types.SimpleNamespace(used_maps=lambda: ["/m/a.tif", "/m/b.tif"])
        import map_prep
        self.patches = [mock.patch.dict(sys.modules, {**mods, "cv2": self.cv2}),
                        mock.patch.object(map_prep, "highalt_prep", mods["map_prep.highalt_prep"], create=True),     # `from map_prep import highalt_prep`
                        mock.patch.object(config, "MODELS", str(self.root / "models"))]
        for p in self.patches:
            p.start()
        from pipelines.high_alt import localizer
        self.L = localizer

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def load(self):
        with contextlib.redirect_stderr(stdio.StringIO()) as err:
            loc = self.L.Localizer().load()
        return loc, err.getvalue()

    def meta(self, **kw):
        m = dict(filename="a.png", lat_sc=26.0, lon_sc=72.0, alt=900.0, yaw=0.0, pitch=0.0, roll=0.0, cam_fx=200.0, cam_fy=200.0, cam_cx=160.0,
                 cam_cy=128.0, cam_k1=None, cam_k2=0.1, cam_k3=None, cam_p1=None, cam_p2=None, alt_takeoff_pt_dem=None,
                 lat_gtruth=26.5, lon_gtruth=72.5)
        m.update(kw)
        return m

    def test_the_locator_gets_every_constant_and_the_maps_in_order(self):
        self.load()
        kw, c = FakeLocator.kw, CONSTANTS
        self.assertEqual(FakeLocator.maps, ["/m/a.tif", "/m/b.tif"])
        t, d = c["run_tile_sh"], c["run_frame_defaults"]
        self.assertEqual((kw["area_radius_m"], kw["topk"], kw["edge_ksize"], kw["reject_rule"], kw["fine_stage"], kw["map_cache"], kw["dem_gate"]),
                         (5000.0, 4, 3, "tile", "rank1", True, True))
        self.assertEqual(kw["height_temps_c"], (10.0, 20.0, 30.0, 40.0, 50.0))
        self.assertEqual((kw["area_pool"], kw["search_m"], kw["trace"]), (2, 70.0, False))
        self.assertFalse(any(k.startswith("fallback") for k in kw))
        from pipelines.high_alt.ppt import fast
        self.assertEqual(fast.tag(), ",".join(k for k in fast.FLAGS if fast.ON.get(k)))
        self.assertTrue(all(fast.ON[k] for k in fast.FLAGS))               # "all"

    def test_the_coarse_gpu_duty_is_set_at_start_up_and_logged(self):
        from pipelines.high_alt.ppt import pace
        with mock.patch.dict(pace.PACE, {"coarse_gpu_duty": 1.0}):
            _, err = self.load()
            self.assertEqual(pace.PACE["coarse_gpu_duty"], CONSTANTS["serve"]["coarse_gpu_duty"])
            self.assertIn(f"coarse GPU duty {CONSTANTS['serve']['coarse_gpu_duty']:g}", err)

    def test_the_cpu_half_of_the_preprocessing_runs_next_to_the_map_side(self):
        """serve.overlap_prep: Restormer on the calling thread, the CPU half in a thread while the map side is prepared, then the Locator with both."""
        self.assertIs(CONSTANTS["serve"]["overlap_prep"], True)
        loc, err = self.load()
        self.assertIn("overlapped with the map side", err)
        with contextlib.redirect_stderr(stdio.StringIO()) as log:
            self.assertIsNotNone(loc.localize_one("/i/a.png", self.meta()))
            img, pre = FakeLocator.seen
            self.assertEqual((img[0], img[1][0]), ("warped", "restored"))
            self.assertEqual(pre, ("map side", (256, 320), 26.0))
            warp = [c for c in self.calls if c[0] == "warp"][-1]
            self.assertEqual(warp[1:], ("high_alt-prep", (256, 320)))
            self.assertEqual(self.calls[0], "restore")                                         # before the thread starts
            self.assertFalse([t for t in threading.enumerate() if t.name == "high_alt-prep"])   # the thread ended before the answer
            self.assertIsNone(loc.localize_one("/i/a.png", self.meta(yaw=666.0)))               # the CPU half failed: no_match, no crash
            self.assertIn("warp failed", log.getvalue())
            FakeLocator.seen = None
            self.assertIsNotNone(loc.localize_one("/i/a.png", self.meta(pitch=666.0)))          # no map side ahead: the Locator does it itself
            self.assertEqual(FakeLocator.seen[1], None)
            self.assertEqual(FakeLocator.seen[0][0], "warped")
            self.assertIn("map side not prepared ahead", log.getvalue())

    def test_overlap_off_is_the_source_order_and_the_same_answer(self):
        loc, _ = self.load()
        a = loc.localize_one("/i/a.png", self.meta())
        on = FakeLocator.seen
        loc.overlap = False
        b = loc.localize_one("/i/a.png", self.meta())
        self.assertEqual((a.lat, a.lon, a.confidence), (b.lat, b.lon, b.confidence))
        self.assertEqual(FakeLocator.seen[1], None)                                             # nothing prepared ahead
        self.assertEqual(FakeLocator.seen[0][0], on[0][0])                                      # the same pre-processed frame
        self.assertEqual([c for c in self.calls if c[0] == "warp"][-1][1], threading.current_thread().name)

    def test_no_dem_file_is_a_soft_fallback(self):
        _, err = self.load()
        self.assertIsNone(FakeLocator.kw["dem_dir"])
        self.assertIn("without a DEM", err)
        (self.root / "models" / "dem").mkdir()
        (self.root / "models" / "dem" / "n26_e072.tif").write_bytes(b"")
        self.load()
        self.assertEqual(FakeLocator.kw["dem_dir"], str(self.root / "models" / "dem"))

    def test_answers_none_when_refused_or_failing_and_never_raises(self):
        loc, _ = self.load()
        with contextlib.redirect_stderr(stdio.StringIO()):
            fix = loc.localize_one("/i/a.png", self.meta())
            self.assertEqual((round(fix.lat, 6), fix.lon, fix.confidence), (26.001, 72.0, 0.75))
            self.assertIsNone(loc.localize_one("/i/a.png", self.meta(alt=2500.0)))        # refused by the tile vote
            self.assertIsNone(loc.localize_one("/i/a.png", self.meta(alt=-1.0)))          # the pipeline raised
            self.assertIsNone(loc.localize_one("/i/missing.png", self.meta()))            # unreadable image
            self.assertIsNone(loc.localize_one("/i/a.png", {}))                           # unusable row

    def test_no_ground_truth_reaches_the_pipeline_and_blanks_are_filled(self):
        loc, _ = self.load()
        loc.localize_one("/i/a.png", self.meta())
        row = [c[1] for c in self.calls if isinstance(c, tuple) and c[0] == "pre"][0]
        self.assertNotIn("lat_gtruth", row)
        self.assertNotIn("lon_gtruth", row)
        self.assertTrue(math.isnan(row["alt_takeoff_pt_dem"]))
        self.assertEqual((row["cam_k1"], row["cam_k3"], row["cam_p1"], row["cam_p2"], row["cam_k2"]), (0.0, 0.0, 0.0, 0.0, 0.1))

    def test_the_answer_does_not_depend_on_what_came_before(self):
        loc, _ = self.load()
        a, b = self.meta(), self.meta(filename="b.png", lat_sc=27.0, alt=700.0)
        with contextlib.redirect_stderr(stdio.StringIO()):
            first = [loc.localize_one("/i/a.png", a), loc.localize_one("/i/b.png", b)]
            second = [loc.localize_one("/i/b.png", b), loc.localize_one("/i/a.png", a)][::-1]
        for x, y in zip(first, second):
            self.assertEqual((x.lat, x.lon, x.confidence), (y.lat, y.lon, y.confidence))

    def test_loading_never_touches_the_process_wide_dem_switch(self):
        (self.root / "models" / "dem").mkdir()
        (self.root / "models" / "dem" / "t.tif").write_bytes(b"")
        before = {k: v for k, v in os.environ.items() if k.startswith("GEOLOC_PREP")}
        self.load()
        self.assertEqual({k: v for k, v in os.environ.items() if k.startswith("GEOLOC_PREP")}, before)


class Dispatch(unittest.TestCase):
    class Pipe:
        def __init__(self, name):
            self.name, self.calls = name, []

        def localize_one(self, image_path, meta, max_seconds=None):
            self.calls.append(meta["filename"])
            return types.SimpleNamespace(lat=26.5, lon=72.5, confidence=0.9)

    def serve(self, alt):
        low, high = self.Pipe("low"), self.Pipe("high")
        out = stdio.StringIO()
        run.serve({"low": low, "high": high}, stdio.StringIO(HEADER + f"a.png,26.1,72.2,{alt},0,0,0,500,500,160,128\n"), out)
        return out.getvalue().splitlines(), low.calls, high.calls

    def test_999_9_goes_low_and_1000_goes_high(self):
        self.assertEqual(self.serve("999.9")[1:], (["a.png"], []))
        out, low, high = self.serve("1000")
        self.assertEqual((low, high), ([], ["a.png"]))
        self.assertEqual(out, ["RESULT,a.png,match,26.50000000,72.50000000,0.900"])

    def test_the_registry_loads_the_high_band_from_this_package(self):
        pipelines = importlib.import_module("common.pipelines")
        self.assertEqual(pipelines.BANDS["high"], "pipelines.high_alt")
        sentinel = object()
        seen = []
        mod = types.SimpleNamespace(load=lambda: sentinel)
        loaded = pipelines.load_pipelines(lambda name: seen.append(name) or mod)
        self.assertEqual(seen, ["pipelines.low_alt", "pipelines.high_alt"])
        self.assertIs(loaded["high"], sentinel)
        with isolated():
            self.assertTrue(callable(importlib.import_module("pipelines.high_alt").load))

    def test_a_failing_high_load_degrades_only_the_high_band(self):
        pipelines = importlib.import_module("common.pipelines")

        def imp(name):
            if name.endswith("high_alt"):
                raise RuntimeError("no weights")
            return types.SimpleNamespace(load=lambda: "low")
        with contextlib.redirect_stderr(stdio.StringIO()):
            self.assertEqual(pipelines.load_pipelines(imp), {"low": "low", "high": None})


class BothPipelinesInOneProcess(unittest.TestCase):
    """The two pipelines share a process and uav_prep.prep_v2 reads its environment once, at import: loading high_alt before or after low_alt must
    leave low_alt DEM-off (and high_alt must not switch the switch on)."""

    def load_both(self, order):
        with isolated(stub=("numpy", "cv2", "torch", "rasterio", "pyproj", "scipy")), tempfile.TemporaryDirectory() as tmp:
            os.makedirs(tmp + "/models/dem")
            open(tmp + "/models/dem/tile.tif", "wb").close()
            os.makedirs(tmp + "/pre/highalt")
            Path(tmp + "/pre/highalt/maps.json").write_text(json.dumps(dict(version=1, maps=[dict(source="a.tif", used="map/a.tif")])))
            with mock.patch.object(config, "MODELS", tmp + "/models"), mock.patch.object(config, "PREPROCESS", tmp + "/pre"), \
                    mock.patch.object(config, "MAP", tmp + "/map"), mock.patch.object(config, "DATA_ROOT", tmp):
                for band in order:
                    mod = importlib.import_module(f"pipelines.{band}_alt")
                    if band == "high":
                        # the real high_alt.load() up to the point where it would need weights: everything it imports resolves, the DEM folder is seen
                        for name in ("pipelines.high_alt.ppt.preprocess", "pipelines.high_alt.ppt.search.locate"):
                            sys.modules[name] = mock.MagicMock(name=name)
                        sys.modules["pipelines.high_alt.ppt.preprocess"].parse_steps = lambda s: tuple(s.split(","))
                        with contextlib.redirect_stderr(stdio.StringIO()):
                            mod.load()
                    else:
                        with self.assertRaises(FileNotFoundError):
                            mod.load()                       # no map: low_alt stops after its environment is set and its imports have run
                self.assertNotIn("GEOLOC_PREP_DEM", os.environ)
                self.assertFalse(sys.modules["uav_prep.prep_v2"].DEM_ON)
                if "high" in order:
                    kw = sys.modules["pipelines.high_alt.ppt.search.locate"].Locator.call_args.kwargs
                    self.assertEqual(kw["dem_dir"], tmp + "/models/dem")      # high_alt has its DEM, by its own setting

    def test_low_then_high(self):
        self.load_both(["low", "high"])

    def test_high_then_low(self):
        self.load_both(["high", "low"])


@unittest.skipUnless(HAVE_NUMPY, "needs numpy")
class NameCollision(unittest.TestCase):
    def test_both_ppt_packages_import_in_one_interpreter_and_are_different(self):
        vendored = CODE / "third_party" / "newprep" / "dem"
        saved_path, saved_mods = list(sys.path), dict(sys.modules)
        try:
            sys.path.append(str(vendored))                      # what uav_prep.prep_v2._demblock does
            old = importlib.import_module("ppt")
            old_gate = importlib.import_module("ppt.dem_gate")
            new = importlib.import_module("pipelines.high_alt.ppt")
            new_gate = importlib.import_module("pipelines.high_alt.ppt.maps.dem_gate")
            self.assertIsNot(old, new)
            self.assertEqual(Path(old.__file__).resolve(), (vendored / "ppt" / "__init__.py").resolve())
            self.assertEqual(Path(new.__file__).resolve(), (PKG / "ppt" / "__init__.py").resolve())
            self.assertEqual(old.__name__, "ppt")
            self.assertEqual(new.__name__, "pipelines.high_alt.ppt")
            # the DemGate this package uses is the vendored file's class, and RampDemGate extends it: no second DemGate
            self.assertEqual(Path(sys.modules[new_gate.DemGate.__module__].__file__).resolve(), (vendored / "ppt" / "dem_gate.py").resolve())
            self.assertTrue(issubclass(new_gate.RampDemGate, new_gate.DemGate))
            self.assertEqual(sorted(n for n in dir(old_gate) if n == "RampDemGate"), [])          # the vendored module has no ramp: it is only an extension
            self.assertIs(sys.modules["ppt"], old)                # importing the high-altitude package did not replace the vendored one
        finally:
            sys.path[:] = saved_path
            for name in set(sys.modules) - set(saved_mods):
                if name == "ppt" or name.startswith(("ppt.", "pipelines.high_alt")):
                    del sys.modules[name]

    def test_ramp_dem_gate_weights(self):
        from pipelines.high_alt.ppt.maps.dem_gate import DemGate, RampDemGate
        g = RampDemGate(dem_type="dsm", h_off=400.0, h_full=800.0)
        self.assertEqual(g.weight(300.0, 0.0), 0.0)
        self.assertAlmostEqual(float(g.weight(600.0, 0.0)), 0.5)
        self.assertEqual(g.weight(900.0, 0.0), 1.0)
        self.assertEqual(g.weight(300.0, 30.0), 1.0)
        plain, ramp = DemGate(dem_type="dsm"), RampDemGate(dem_type="dsm")                 # no ramp given: behaves as DemGate
        for alt, dz in ((300.0, 0.0), (600.0, 5.0), (900.0, 20.0)):
            self.assertEqual(float(plain.weight(alt, dz)), float(ramp.weight(alt, dz)))


class Moved(unittest.TestCase):
    def test_the_dropped_files_stay_out(self):
        for name in ("run_tile.sh", "compare_sigma.sh", "run_frame.py", "evaluate.py", "compare_timing.py", "equiv_check.py", "equiv_subset_12.csv"):
            self.assertFalse(list(CODE.rglob(name)), name)
        self.assertFalse(list(CODE.rglob("restormer_thermal_merged.pth")))


if __name__ == "__main__":
    unittest.main()
