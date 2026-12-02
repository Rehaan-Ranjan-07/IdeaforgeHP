"""The high-altitude Localizer: ONE frame in, one answer out (the per-frame logic of the source package's scripts/run_frame.py).

    read the frame -> Preprocessor (Restormer, MaDCoW, mapped back to the raw grid) -> Locator.locate (coarse search, precise check of coarse rank 1,
    re-check, refinement, height sweep, tile vote) -> a Fix when the tile vote answers, else None (no_match)

Serving has one frame at a time, so the source's `prefetch` (pre-process the next frame while this one is matched) cannot apply; instead the CPU half of
this frame's own pre-processing runs next to the map side of this frame's own coarse search (_locate_overlapped; same answer, less time).

Every setting comes from constants.json. The position is the UAV's (WGS84). The row's own intrinsics, `alt` (above take-off), `alt_takeoff_pt_dem` and the
+-5 km prior `lat_sc` / `lon_sc` are used as the source does; no ground-truth column is ever read (they are dropped from the row first).

Per-image rule: what is loaded at start-up (map reader and its verified copies, DEM tiles, weights) is read-only, and the package keeps nothing from one
frame to the next; so an answer is the same whatever came before it. A failure of any kind answers None, never an exception.
"""
import json
import math
import os
import sys
import threading

from common import config

HERE = os.path.dirname(os.path.abspath(__file__))
GROUND_TRUTH = ("lat_gtruth", "lon_gtruth")
ZERO_IF_MISSING = ("cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2")      # camera_from_meta: a missing distortion term counts as 0


class Fix:
    def __init__(self, lat, lon, confidence):
        self.lat, self.lon, self.confidence = lat, lon, confidence


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


def _meta_row(meta):
    """The row as the source's pandas row was: every column but the ground truth, a blank number as NaN (a blank distortion term as 0)."""
    d = {k: (float("nan") if v is None else v) for k, v in meta.items() if k not in GROUND_TRUTH}
    for k in ZERO_IF_MISSING:
        v = d.get(k)
        if v is None or not math.isfinite(v):
            d[k] = 0.0
    return d


def _has_tiles(folder):
    return os.path.isdir(folder) and any(f.lower().endswith((".tif", ".tiff")) for f in os.listdir(folder))


class Localizer:
    def __init__(self):
        self.loc = self.pre = None
        self.overlap = False

    def load(self):
        """Start-up (before READY). Raises when something is missing; common.pipelines then answers no_match for this band."""
        c = self.c = json.load(open(os.path.join(HERE, "constants.json")))
        t, d = c["run_tile_sh"], c["run_frame_defaults"]
        from map_prep import highalt_prep
        from pipelines.high_alt.ppt import fast, pace
        from pipelines.high_alt.ppt.preprocess import Preprocessor, parse_steps
        from pipelines.high_alt.ppt.search.locate import Locator

        maps = highalt_prep.used_maps()                       # the verified 0.56 m maps of the map preparation (raises if it has not run)
        fast.set_flags(t["fast"])
        duty = pace.set_duty(c["serve"].get("coarse_gpu_duty", 1.0))   # share of the time the GPU works in the coarse scoring loop (1.0 = not paced)
        steps = parse_steps(t["preprocess"])
        self.pre = Preprocessor(steps) if steps else None
        self.overlap = bool(c["serve"].get("overlap_prep", False))     # the CPU half of the pre-processing next to the coarse search's map side
        # This pipeline's own DEM setting: the folder below /data/models. It never reads or sets GEOLOC_PREP_DEM or any prep_v2 state.
        dem = os.path.join(config.MODELS, c["serve"]["dem_folder"])
        dem_dir = dem if _has_tiles(dem) else None
        if dem_dir is None:
            _log(f"high_alt: no DEM tile under {dem}: serving without a DEM (the metadata altitude is the height above ground, flat ground, "
                 "no height gate and no terrain in the tilt refinement)")
        self.loc = Locator(
            maps, dem_dir=dem_dir, area_radius_m=t["area_radius_m"], topk=t["topk"], area_pool=d["area_pool"], edge_ksize=t["edge_ksize"],
            reject_rule=t["reject"], reject_thr=d["reject_thr"], skip_fine_if_refused=d["reject_skip_fine"], search_m=d["search_m"],
            map_offset_ne=d["map_offset_ne"], height_temps_c=tuple(float(v) for v in t["height_temps_c"]), coarse_only=d["coarse_only"],
            no_fine=d["no_fine"], fine_stage=None if t["fine_stage"] == "auto" else t["fine_stage"], trace=False, map_cache=t["map_cache"],
            dem_gate="demgate" in steps)
        _log(f"high_alt ready: {len(maps)} map file(s), DEM {'on' if dem_dir else 'off'}, preprocessing {','.join(steps) or 'none'}, fast {fast.tag()}, "
             f"coarse GPU duty {duty:g}, pre-processing {'overlapped with the map side' if self.overlap and self.pre is not None else 'in turn'}")
        return self

    def localize_one(self, image_path, meta, max_seconds=None):
        """A Fix, or None for no_match (refused by the tile vote, nothing matched, or any failure). `meta` is io.parse_row's dictionary.
        max_seconds is part of the pipeline interface; the package's Locator has no time limit and one chain per frame, so it is not used."""
        try:
            return self._answer(image_path, meta)
        except Exception as exc:                              # noqa: BLE001
            _log(f"high_alt: {os.path.basename(image_path)}: {exc!r}")
            return None

    def _locate_in_turn(self, img, m):
        """The source package's order: all of the pre-processing, then the Locator."""
        if self.pre is not None:
            img = self.pre(img, m)
        return self.loc.locate(img, m)

    def _locate_overlapped(self, img, m):
        """The same work on the same frame, with two parts side by side (constants.json serve.overlap_prep). The second half of the pre-processing
        (MaDCoW, Wallis, back to the raw grid) runs on the CPU only, for seconds, and the map side of the coarse search (map window, map features,
        spectra) does not need the frame's pixels, only its metadata row. So: Restormer first, on this thread as before; then the CPU half in a
        thread while this thread prepares the map side; then the Locator with both. Each part computes what it computed before from the same
        inputs, so the answer is the one _locate_in_turn gives; only this frame's own image and row are used, and the thread ends before the
        answer."""
        x = self.pre.restore(img)
        box = {}

        def cpu_half():
            try:
                box["img"] = self.pre.warp(x, img.shape, m)
            except BaseException as exc:                      # noqa: BLE001  (handed to the caller below)
                box["err"] = exc

        th = threading.Thread(target=cpu_half, name="high_alt-prep", daemon=True)
        th.start()
        coarse = None
        try:
            coarse = self.loc.prepare_coarse(img.shape, m)
        except Exception as exc:                              # noqa: BLE001  (the Locator then works the map side out itself, as in_turn does)
            _log(f"high_alt: map side not prepared ahead ({exc!r}); continuing in turn")
        finally:
            th.join()
        if "err" in box:
            raise box["err"]
        return self.loc.locate(box["img"], m, coarse_pre=coarse)

    def _answer(self, image_path, meta):
        import cv2
        m = _meta_row(meta)
        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)    # raw 16-bit, single channel
        if img is None:
            raise FileNotFoundError(f"cannot read {image_path}")
        out = self._locate_overlapped(img, m) if (self.pre is not None and self.overlap) else self._locate_in_turn(img, m)
        if out.get("status") != "ok":
            return None
        lat, lon = float(out["lat"]), float(out["lon"])
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return None
        conf = float(out.get("tile_cons", float("nan")))      # the tile vote's share of agreeing tiles (>= 4/9 to answer)
        return Fix(lat, lon, conf if math.isfinite(conf) else 0.0)
