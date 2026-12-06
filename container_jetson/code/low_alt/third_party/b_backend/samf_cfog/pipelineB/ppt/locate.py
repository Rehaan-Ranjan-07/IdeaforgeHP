"""One-call entry point for the final pipeline (for the container / I-O team).

    loc = Locator(["map_a.tif", "map_b.tif"], "config/camera_calib.json", dem_dir="data/dem")
    out = loc.locate(img16, row)   # row: dict / pandas row with the organisers' metadata columns
    # out = {"status": "ok" | "no_match", "lat": ..., "lon": ..., "score": ..., "stage": ..., "ms": ...}

Steps: camera correction (calibration file) -> height above ground (altitude + take-off ground height
- DEM ground height at the search centre) -> flatten (PPT) -> whole-picture search (CFOG, 5 small turns)
around the search centre -> safety rule (score >= 0.08 AND 4-part crop test within 20 m) -> else LoFTR ->
MatchAnything -> else "no match". Works on the raw 16-bit single-channel frame.

Whole-area mode (final test: start point up to 5 km off): Locator(..., area_radius_m=5000) runs ppt/area.py
instead: coarse search over the whole disc with the frame scale following the DEM ground height -> top
candidates (+ optional candidates from another method, e.g. DINOv2 retrieval: locate(img, m,
extra_candidates=[(lat, lon), ...])) -> precise check of each -> strict area rule -> answer or "no match".
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .camera import Camera
from .geo import LocalFrame, MosaicRaster, OrthoRaster
from .geometry import FixedMountAdapter, boresight
from .pipeline import Frame, localize_cascade

# Problem-statement mounting: image right = UAV left, image down = UAV front (verified on the dev set)
R_BC_PS = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)


def open_map(paths, pyramid: bool = False):
    """One or more georeferenced map files read as ONE seamless map. A single multi-band image (e.g.
    Airbus Pleiades Neo, 6 bands) is turned into gray from its red/green/blue bands (ppt.geo.visible_bands).
    pyramid: use the pre-shrunk copies from scripts/prepare_map.py for the whole-area search (if present)."""
    paths = [str(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    if len(paths) > 1:
        return MosaicRaster(paths, pyramid=pyramid)
    return OrthoRaster(paths[0], pyramid=pyramid)   # bands: ppt.geo.visible_bands (colour labels, checked)


# Near-mode turn tries around the metadata heading (2026-11-09): -12..12 deg in 1.5 deg steps, searched coarse-to-fine.
# Dev frames: compass errors of up to ~12 deg on some flights -> +-3 missed them (0.957 -> 1.000 on 200 frames, and 1.000
# on all 500 WITHOUT calibration with scale tries); independent Thermal-UAV (5 scenes x 60): 0 wrong either way, 0.971 vs
# 0.963 with the point fallback, ~0.25 s more per photo (RESEARCH.md s.37c-e). Whole-area mode keeps +-3 (area_kw).
ROTATIONS_WIDE = tuple(v / 10 for v in range(-120, 121, 15))   # -12, -10.5, ..., 12 (17 tries)
ROTATIONS_NARROW = (-3.0, -1.5, 0.0, 1.5, 3.0)
# 5 km mode (2026-11-10, RESEARCH.md s.46): wide headings there too - coarse pass -12..12 in 3 deg steps (9 passes),
# precise checks -12..12 coarse-to-fine; 200 dev frames 0.868 -> 0.960, true spot in the top 16 95% -> 100%,
# +2.3 s per photo on the laptop GPU. Strong answers need margin 0.01 (with 17 tries per candidate a look-alike beat the
# true spot by 0.0045 under the no-margin rule).
AREA_COARSE_ROTATIONS = (-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0)


class Locator:
    def __init__(self, map_paths, calib=None, dem_dir=None, search_m: float = 70.0,
                 rotations=ROTATIONS_WIDE, map_offset_ne=None, max_off_nadir_deg: float = 60.0,
                 min_score: float = 0.08, crop_max_m: float = 20.0, points_fallback: bool = True,
                 refine: bool = False, crop_sigma: float = 0.0, gpu_features: bool = True,
                 time_budget_s: float | None = None, area_radius_m: float = 0.0, area_kw: dict | None = None,
                 map_pyramid: bool = False, feature_map=None, scales=(1.0,), lookalike=None, try_search: str = "c2f",
                 log_candidates: bool = False, search_gsd: float | None = 1.0, refine_min_h: float = 300.0,
                 search_px: int | None = None):
        """calib: path or dict from scripts/d1_calib.py (camera part); map_offset_ne: known shift of THIS map
        vs GPS (m, north/east), default from the calibration or 0. search_m: how far from the search centre
        the drone may be (tested: works with the centre up to 150 m off at search_m=170)."""
        self.map = open_map(map_paths, pyramid=map_pyramid)
        if isinstance(calib, (str, Path)):
            calib = json.loads(Path(calib).read_text())
        self.calib = calib or {}
        self.dem = None
        if dem_dir:
            from .dem import DEM
            self.dem = DEM.from_folder(Path(dem_dir))
        off = map_offset_ne if map_offset_ne is not None else self.calib.get("map_offset_ne_m", [0.0, 0.0])
        self.off = np.asarray(off, float)
        self.search_m, self.rotations, self.mo = search_m, tuple(rotations), max_off_nadir_deg
        self.min_score, self.crop_max_m = min_score, crop_max_m
        # refine: tilt + position from block matches (strongly helps above ~500 m); crop_sigma: crop limit =
        # max(crop_max_m, crop_sigma x PS sigma) (use 2.4 for high altitude); gpu_features: same features on the GPU
        self.refine, self.crop_sigma, self.gpu_features = refine, crop_sigma, gpu_features
        self.time_budget_s = time_budget_s  # e.g. 20 on the Jetson: fallback stages are skipped after that
        # scales: photo-scale tries in the whole-picture match, e.g. (0.92, 0.96, 1, 1.04, 1.08): the true height /
        # focal length is found per photo instead of trusting a scale learned on other flights (calibration-free)
        self.scales = tuple(float(v) for v in scales)
        # lookalike (d, m): refuse a whole-picture answer unless it beats every turn/scale try pointing more than
        # d x PS sigma away by >= m (catches a look-alike winning at the wrong scale; scripts/c2_scale_rule.py)
        self.lookalike = tuple(float(v) for v in lookalike) if lookalike else None
        # try_search: "c2f" (default since 2026-11-09) = coarse-to-fine walk over the turn x scale tries
        # (ppt.dense._c2f_order; same answers on replayed dev logs with ~half the tries); "grid" = every try (old)
        assert try_search in ("grid", "c2f"), try_search
        self.try_search = try_search
        self.log_candidates = bool(log_candidates)   # whole-area mode: add every candidate to the output (diagnostics)
        # search_gsd (m): near mode searches all turn tries at this coarser ground pixel when the photo's own is finer
        # (low altitude), then refines the winning turn at full resolution in a small window; a doubtful coarse answer
        # (crop spread > 3 m) runs the full search instead. Default 1.0 since 2026-11-10: all 500 dev frames 1.000 /
        # 0 wrong as without it, wrong-area false answers 4/100 as without it, CPU 4x faster (None/0 = off).
        # gpu_features default True: features() uses the GPU when CUDA exists and the CPU otherwise (identical numbers).
        self.search_gsd = float(search_gsd) if search_gsd else None
        self.refine_min_h = float(refine_min_h)   # near mode: tilt refinement only from this height up (speed)
        self.search_px = int(search_px) if search_px else None   # option: size rule for the turn search (see pipeline)
        self._warned = set()
        if self.calib.get("agl_from_dem") and self.dem is None:
            self._warn("nodem", "WARNING: the camera calibration expects ground heights from a DEM (agl_from_dem) "
                       "but no DEM folder was given -> heights may be ~5% off. Pass dem_dir / --dem.")
        # whole-area mode (0 = off): search the whole disc of this radius around the given position;
        # area_kw: options for ppt.area.area_localize (max_px, topk, min_score, crop_sigma, margin, ...)
        self.area_radius_m = float(area_radius_m or 0.0)
        # early stop: same answers on 132 replayed dev frames with 5-8 instead of 16 precise checks (a5_early_stop.py)
        # max_bands 4: fewer frame-scale hypotheses = fewer look-alikes and faster (36 dev frames: top-16 hit 94% vs 92%,
        # 0 wrong vs 1, coarse 6.5 vs 8.6 s; RESEARCH.md s.33)
        # safety rule (2026-11-09, user OK "go with recommended"): fine score >= 0.10, crop spread <= max(0.5 PS sigma,
        # 4 photo px), margin 0.03 over the runner-up; when that refuses, CFOG block agreement (12, 8) among the top 3.
        # All 500 dev frames, 5 km start, honest halves: 0.759 -> 0.861, 0 wrong (a8_block_rule.py); 36 low frames end
        # to end 0.778, 0 wrong; SIMULATED 500-3000 m 0.905/0.900/0.940/0.77/0.79, 0 wrong (RESEARCH.md s.34-36)
        # whole-area turn tries: wide since 2026-11-10 (AREA_COARSE_ROTATIONS for the coarse pass, ROTATIONS_WIDE c2f for
        # the precise checks; the speed-ups of 9-10 Nov made them affordable)
        # 2026-11-09 night (RESEARCH.md s.40-42): early stop only after >= 4 checks (the plain one answered 2 Changsha
        # look-alikes whose true spot was never checked), strong rule (best >= 0.15 needs no margin), re-check +-250 m
        # around the winner and MOVE to a clearly better spot. Dev all 500: same decisions as checking all 16 with ~7
        # checks; re-check confirmed all 432 dev answers. Changsha end to end 0.791, 0 wrong (was 0.751, 2 wrong).
        self.area_kw = dict(max_px=5000, topk=16, early_stop=(0.15, 0.03, 4), max_bands=4, min_score=0.10, crop_px=4.0,
                            block_check=(12, 8), strong=(0.15, 0.01), recheck=(250.0, "move"),
                            rotations=ROTATIONS_WIDE, try_search="c2f",
                            coarse_rotations=AREA_COARSE_ROTATIONS) | dict(area_kw or {})
        # feature_map: precomputed coarse map features (scripts/prepare_map.py --features) -> the pooled fingerprint
        # (area_kw pool=K) without the ~10 s live map work per frame
        self.fmap = None
        if feature_map:
            from .featmap import FeatureMap
            self.fmap = FeatureMap(feature_map)
            self.area_kw.setdefault("pool", self.fmap.K)
        self.points_fallback = points_fallback  # LoFTR -> MatchAnything when the dense step is unsure (slow;
        # rescued 0 frames on the dev set -> set False on the Jetson to keep every frame well under 30 s)

    def _warn(self, key, msg):
        if key not in self._warned:
            self._warned.add(key)
            print(msg, flush=True)

    def _ground(self, lat, lon):
        if self.dem is None:
            return None
        z = self.dem.height(np.atleast_1d(lat), np.atleast_1d(lon))[0]
        return None if not np.isfinite(z) else float(z)

    def frame_from_meta(self, img, m, ground="centre"):
        """Camera, corrected attitude and height above ground for one frame. ground: "centre" = DEM ground height
        at the search centre (lat_sc, lon_sc); a number = that ground height (m); None = raw altitude."""
        g = lambda k, d=0.0: float(m[k]) if k in m and m[k] == m[k] else d  # noqa: E731  (NaN -> default)
        c = self.calib
        fs = c.get("focal_scale", 1.0)
        h_img, w_img = img.shape[:2]
        cam = Camera(w_img, h_img, g("cam_fx") * fs, g("cam_fy") * fs, g("cam_cx"), g("cam_cy"),
                     (g("cam_k1"), g("cam_k2"), g("cam_p1"), g("cam_p2"), g("cam_k3")), "pinhole")
        R_bc = R_BC_PS @ boresight(*c.get("boresight_deg", [0.0, 0.0, 0.0]))
        yaw = g("yaw")
        ys, yc = c.get("yaw_harmonic_deg", [0.0, 0.0])
        yaw = yaw + ys * np.sin(np.radians(yaw)) + yc * np.cos(np.radians(yaw))
        alt = g("alt")
        # height above the ground under the drone = altitude (above take-off) + take-off ground height - ground
        # height at the search centre; needs BOTH the take-off height (metadata) and the DEM
        ground_arg, ground, takeoff = ground, None, g("alt_takeoff_pt_dem", np.nan)
        if c.get("agl_from_dem"):
            if not np.isfinite(takeoff):
                self._warn("notakeoff", "WARNING: metadata has no alt_takeoff_pt_dem -> using the altitude as height.")
            elif ground_arg != "centre":
                ground = ground_arg
            else:
                ground = self._ground(g("lat_sc"), g("lon_sc"))
                if ground is None and self.dem is not None:
                    self._warn("outside", "WARNING: search centre outside the DEM tiles -> using the altitude as "
                               "height (download the Copernicus GLO-30 tile for this area, see README_TEAM.md).")
        base = alt + takeoff - ground if ground is not None else alt
        h = c.get("height_scale", 1.0) * base + c.get("height_offset_m", 0.0)
        return Frame(img, cam, (yaw, g("pitch"), g("roll")), h, FixedMountAdapter(R_bc)), cam

    def _dense_kw(self):
        kw = dict(rotations=self.rotations)
        if len(self.scales) > 1 or self.scales[0] != 1.0:
            kw["scales"] = self.scales
        if self.try_search != "grid":
            kw["try_search"] = self.try_search
        if self.search_gsd:
            kw["search_gsd"] = self.search_gsd
        if self.refine_min_h > 0:
            kw["refine_min_h"] = self.refine_min_h
        if self.search_px and self.search_gsd:
            kw["search_px"] = self.search_px
        if self.gpu_features:
            from .area import features
            kw["feat"] = features
        return kw

    def height_fn(self, m, fr):
        """Vectorised flying height above ground at map-frame positions (N, 2) for the area search, or None when
        the height cannot follow the terrain (no DEM / take-off height / DEM-based calibration)."""
        c = self.calib
        takeoff = float(m["alt_takeoff_pt_dem"]) if "alt_takeoff_pt_dem" in m and m["alt_takeoff_pt_dem"] == m["alt_takeoff_pt_dem"] else np.nan
        if self.dem is None or not c.get("agl_from_dem"):
            return None
        if not np.isfinite(takeoff):
            # no take-off ground height in the metadata: assume the drone took off at the typical ground height of
            # the search area (median DEM over the disc) - much better than ignoring the terrain
            R = self.area_radius_m or 1000.0
            g = np.linspace(-R, R, 41)
            N, E = np.meshgrid(g, g)
            la, lo = fr.ne_to_latlon(np.column_stack([N.ravel(), E.ravel()]))
            z = self.dem.height(la, lo)
            if not np.isfinite(z).any():
                return None
            takeoff = float(np.nanmedian(z))
            self._warn("takeoff_med", "WARNING: no alt_takeoff_pt_dem -> take-off ground = median DEM of the search area.")
        alt, hs, ho = float(m["alt"]), c.get("height_scale", 1.0), c.get("height_offset_m", 0.0)

        def fn(ne_map):
            la, lo = fr.ne_to_latlon(np.asarray(ne_map, float).reshape(-1, 2) - self.off)
            z = self.dem.height(la, lo)
            z = np.where(np.isfinite(z), z, np.nanmedian(z) if np.isfinite(z).any() else 0.0)
            return hs * (alt + takeoff - z) + ho
        return fn

    def locate_area(self, img, m, extra_candidates=()) -> dict:
        """Whole-area search (start point up to area_radius_m off). extra_candidates: [(lat, lon), ...] from
        another candidate generator, checked with the same precise matcher and safety rule."""
        from .area import area_localize
        t = time.perf_counter()
        fr = LocalFrame(float(m["lat_sc"]), float(m["lon_sc"]), self.map.crs)  # origin = search centre

        hfn = self.height_fn(m, fr)
        F_raw = self.frame_from_meta(img, m, ground=None)[0]

        def frame_fn(ne_map):
            # one height model for the coarse search and the precise checks: height above the ground at ne_map
            if ne_map is None or hfn is None:
                return F_raw
            return replace(F_raw, h=float(hfn(np.asarray(ne_map, float).reshape(1, 2))[0]))

        extra = []
        for la, lo in extra_candidates or ():
            extra.append(tuple(fr.latlon_to_ne(float(la), float(lo))[0] + self.off))
        res = area_localize(frame_fn, lambda w: self.map.sample_window(fr, w), self.off.copy(), self.area_radius_m,
                            extra_candidates_ne=extra, max_off_nadir_deg=self.mo,
                            refine=True, height_fn=hfn, feat_sampler=self.fmap.sampler(fr) if self.fmap else None,
                            **({"time_budget_s": self.time_budget_s, "scales": self.scales} | self.area_kw))
        inf = res.get("info", {})
        out = dict(status="no_match", lat=np.nan, lon=np.nan, score=res.get("dense_score", np.nan), stage="area",
                   ms=(time.perf_counter() - t) * 1000,
                   # timing for the Jetson: map read / features / whole coarse step (s), candidates checked precisely
                   t_map=inf.get("t_map", np.nan), t_feat=inf.get("t_feat", np.nan), t_coarse=inf.get("t_total", np.nan),
                   n_checked=sum(1 for c in res.get("candidates", []) if "fine_ok" in c),
                   decided_by=res.get("decided_by", "score") if res.get("success") else "")
        if "recheck_action" in inf:   # area_kw recheck=(radius_m, mode) (off by default)
            out.update(recheck_action=inf["recheck_action"], recheck_score=inf.get("recheck_score", np.nan),
                       recheck_dist_m=inf.get("recheck_dist_m", np.nan))
        if self.log_candidates:   # diagnostics: every coarse candidate (lat, lon, coarse score, fine score, crop m)
            cl = []
            for c in res.get("candidates", []):
                cla, clo = fr.ne_to_latlon(np.array([[c["ne"][0] - self.off[0], c["ne"][1] - self.off[1]]]))
                cl.append([round(float(cla[0]), 7), round(float(clo[0]), 7), round(float(c.get("score", np.nan)), 4),
                           round(float(c.get("fine_score", np.nan)), 4), round(float(c.get("crop_max_m", np.nan)), 1)])
            out["cands"] = json.dumps(cl)
        if res.get("success"):
            la, lo = fr.ne_to_latlon(np.array([[res["est_n"] - self.off[0], res["est_e"] - self.off[1]]]))
            out.update(status="ok", lat=float(la[0]), lon=float(lo[0]))
        return out

    def locate(self, img, m, extra_candidates=()) -> dict:
        if self.area_radius_m > 0:
            return self.locate_area(img, m, extra_candidates)
        t = time.perf_counter()
        F, cam = self.frame_from_meta(img, m)
        fr = LocalFrame(float(m["lat_sc"]), float(m["lon_sc"]), self.map.crs)  # origin = search centre
        res = localize_cascade(F, lambda w: self.map.sample_window(fr, w), self.off.copy(), F.h / cam.fx,
                               search_m=self.search_m, max_off_nadir_deg=self.mo, dense="first",
                               dense_min_score=self.min_score, dense_gate="and", dense_crop_max_m=self.crop_max_m,
                               dense_kw=self._dense_kw(), dense_refine=self.refine, dense_crop_sigma=self.crop_sigma,
                               time_budget_s=self.time_budget_s,
                               **({} if self.points_fallback else {"stages": ()}))
        out = dict(status="no_match", lat=np.nan, lon=np.nan, score=res.get("dense_score", np.nan),
                   stage=str(res.get("stage", "")), ms=(time.perf_counter() - t) * 1000,
                   scale=res.get("dense_scale", np.nan), h=F.h, second=res.get("dense_second", np.nan),
                   crop_m=res.get("crop_max_m", np.nan))
        if "n_blocks" in res:   # tilt refinement diagnostics (--refine): blocks used, accepted?, tilt change, fit gain
            out.update(n_blocks=res.get("n_blocks"), refined=bool(res.get("refined", False)),
                       refine_dev_deg=res.get("refine_dev_deg", np.nan),
                       refine_gain=res.get("refine_rms_px", np.nan) / max(res.get("refine_rms_fixed_px", np.nan), 1e-9))
        tries = res.get("dense_tries")
        if tries:  # best score of a turn/scale try that points more than 1 PS sigma away: a look-alike
            from .scoring import ps_sigma
            sig = float(ps_sigma(F.h, cam.fx))
            dist = lambda k: (lambda tt: [x[2] for x in tt if np.hypot(x[3], x[4]) > k * sig])(tries)  # noqa: E731
            far = dist(1.0)
            out["alt_score"] = max(far) if far else np.nan
            out["tries"] = json.dumps(tries)
            if self.lookalike and res.get("success") and res.get("stage") == "dense":
                far = dist(self.lookalike[0])
                if far and res["dense_score"] - max(far) < self.lookalike[1]:
                    res["success"], out["stage"] = False, "dense_lookalike"
        if res.get("success") and "est_n" in res:
            ne = np.array([[res["est_n"] - self.off[0], res["est_e"] - self.off[1]]])
            la, lo = fr.ne_to_latlon(ne)
            out.update(status="ok", lat=float(la[0]), lon=float(lo[0]))
        return out
