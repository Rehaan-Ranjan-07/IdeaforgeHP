"""One-call entry point of the pipeline.

    loc = Locator(["map_a.tif", "map_b.tif"], dem_dir="data/dem", area_radius_m=5000)
    out = loc.locate(img16, row)   # row: dict / pandas row with the organisers' metadata columns
    # out["status"]: "ok" (answered: lat, lon) | "refused" (refusal rule; lat/lon empty, the would-be answer is in
    #                lat_answer / lon_answer) | "no_match" (nothing could be matched)

Every photo is corrected from ITS OWN metadata row only (+ the DEM) - no camera calibration, nothing learned from other
photos, so a single frame can be processed on its own:
  camera from the metadata as given (cam_fx/fy/cx/cy + cam_k1/k2/k3/p1/p2 undistort the photo) -> height above ground
  (altitude + take-off ground height - DEM ground height; the raw altitude without a DEM) -> flatten to a north-up nadir
  view (PPT: yaw/pitch/roll + mounting R_BC_PS, undistortion in the same warp) -> CFOG (Sobel 5x5) matching.

Whole-area mode (area_radius_m > 0, the start point may be kilometres off; tested with 5000):
  1. coarse search over the square start +- R (ppt.search.area.area_coarse) -> peaks in coarse-score order
  2. refusal rule on the two best coarse scores (ppt.search.reject; default relative gap (s1 - s2) / s1 <= 0.227)
  3. precise check of the top-K peaks only (K = topk, default 4) -> winner = highest coarse score among those passing
     the score bar and crop test -> +-250 m re-check -> tilt refinement (ppt.search.area.area_fine)
  A refused frame is still located (unless skip_fine_if_refused) so the log keeps the would-be answer.
Near mode (area_radius_m = 0, the start point is close): one precise whole-picture search in +-search_m around the start
(ppt.search.pipeline.localize_dense, 17 turn tries walked coarse-to-fine, two-resolution search below ~200 m, tilt
refinement from 300 m up). No coarse candidates there, so the refusal rule does not apply: every estimate is answered.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..photo.camera import camera_from_meta
from ..maps.geo import LocalFrame, open_map
from ..photo.geometry import FixedMountAdapter
from . import reject as _reject
from .area import AREA_COARSE_ROTATIONS, ROTATIONS_WIDE
from .pipeline import Frame, localize_dense

# Problem-statement mounting: image right = UAV left, image down = UAV front (verified on the dev set)
R_BC_PS = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)


class Locator:
    def __init__(self, map_paths, dem_dir=None, area_radius_m: float = 0.0, topk: int = 4, area_pool: int = 2,
                 edge_ksize: int = 5, reject_rule: str = _reject.DEFAULT_RULE, reject_thr: float | None = None,
                 skip_fine_if_refused: bool = False, search_m: float = 70.0, map_offset_ne=None,
                 map_pyramid: bool = True, max_off_nadir_deg: float = 60.0, refine: bool = True):
        """map_paths: map GeoTIFF(s), read as one map (map_pyramid: use the pre-shrunk ppt_derived/<stem>.xN.tif copies
        made by scripts/prepare_map.py for big windows). dem_dir: Copernicus GLO-30 tiles -> height above the ground
        under the drone (altitude + take-off ground height - DEM ground height) and terrain in the tilt refinement;
        None = the metadata altitude as the height, flat ground. area_radius_m: whole-area mode (0 = near mode).
        topk: coarse candidates that get the precise check. area_pool: pooled coarse fingerprint K (2; only active for
        low frames). edge_ksize: CFOG derivative kernel (5 = sobel5, 3 = the original). reject_rule / reject_thr: the
        refusal rule (ppt.search.reject). map_offset_ne: known shift of THIS map vs GPS (m, north/east), default 0.
        search_m: near mode, how far from the start point the drone may be."""
        from ..matching import dense as _dense
        _dense.reset_edge()
        self.edge_cfg = _dense.set_edge(ksize=edge_ksize)
        if reject_rule not in _reject.RULES:
            raise ValueError(f"reject_rule must be one of {_reject.RULES}")
        self.reject_rule, self.reject_thr = reject_rule, reject_thr
        self.skip_fine_if_refused = bool(skip_fine_if_refused)
        self.map = open_map(map_paths, pyramid=map_pyramid)
        self.dem = None
        if dem_dir:
            from ..maps.dem import DEM
            self.dem = DEM.from_folder(Path(dem_dir))
        self.off = np.asarray(map_offset_ne if map_offset_ne is not None else [0.0, 0.0], float)
        self.search_m, self.mo, self.refine = float(search_m), float(max_off_nadir_deg), bool(refine)
        self.area_radius_m = float(area_radius_m or 0.0)
        self.topk = int(topk)
        if self.topk < 1:
            raise ValueError("topk must be >= 1")
        # whole-area settings as tested (Rajasthan 182, 25 Nov 2026); see ppt.search.area for what each one does
        self.coarse_kw = dict(topk=self.topk, max_px=5000, coarse_rotations=AREA_COARSE_ROTATIONS, max_off_nadir_deg=self.mo,
                              min_height_m=20.0, max_bands=4, smooth_frac=0.5, band_px=4.0, pool=int(area_pool),
                              pool_sigma=3.0)
        self.fine_kw = dict(topk=self.topk, rotations=ROTATIONS_WIDE, try_search="c2f", scales=(1.0,), min_score=0.10,
                            crop_sigma=0.5, crop_px=4.0, max_off_nadir_deg=self.mo, min_height_m=20.0, recheck_m=250.0,
                            refine=True)
        # near-mode settings as tested (Rajasthan 500, start <= 50 m): 17 turn tries coarse-to-fine; turn search at 1 m
        # ground pixel when the photo's own is finer, then the winning turn at full resolution; tilt refinement only
        # from 300 m up (below, a 0.5 deg tilt error is < 3 m)
        self.near_kw = dict(rotations=ROTATIONS_WIDE, try_search="c2f", search_gsd=1.0, refine_min_h=300.0)
        self._warned = set()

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
        """Camera, attitude and height above ground for one frame, all from the metadata as given: the lens
        (cam_fx/fy/cx/cy, cam_k1/k2/k3/p1/p2) undistorts the photo while it is flattened, the mounting is the
        problem-statement one (R_BC_PS). ground: "centre" = DEM ground height at the search centre (lat_sc, lon_sc);
        a number = that ground height (m); None = raw altitude (also the fallback when there is no DEM)."""
        g = lambda k, d=0.0: float(m[k]) if k in m and m[k] == m[k] else d  # noqa: E731  (NaN -> default)
        h_img, w_img = img.shape[:2]
        cam = camera_from_meta(m, w_img, h_img)   # this photo's own intrinsics + distortion, nothing from other photos
        # height above the ground under the drone = altitude (above take-off) + take-off ground height - ground
        # height at the search centre; needs BOTH the take-off height (metadata) and the ground height (DEM)
        h, takeoff = g("alt"), g("alt_takeoff_pt_dem", np.nan)
        if isinstance(ground, str) and ground == "centre":
            ground = self._ground(g("lat_sc"), g("lon_sc"))
            if ground is None and self.dem is not None:
                self._warn("outside", "WARNING: search centre outside the DEM tiles -> using the altitude as height.")
        if ground is not None:
            if np.isfinite(takeoff):
                h = h + takeoff - float(ground)
            else:
                self._warn("notakeoff", "WARNING: metadata has no alt_takeoff_pt_dem -> using the altitude as height.")
        return Frame(img, cam, (g("yaw"), g("pitch"), g("roll")), h, FixedMountAdapter(R_BC_PS)), cam

    def ground_z_fn(self, fr):
        """DEM terrain for the tilt refinement: fn(ground_ne (N, 2), est_ne) -> ground heights (m, up) of the matched
        map points relative to the ground under the answer est_ne (map-frame metres). None without a DEM (flat
        ground); places outside the DEM tiles count as flat."""
        if self.dem is None:
            return None

        def fn(ground_ne, est_ne):
            ne = np.vstack([np.asarray(est_ne, float).reshape(1, 2), np.asarray(ground_ne, float).reshape(-1, 2)])
            la, lo = fr.ne_to_latlon(ne - self.off)
            z = self.dem.height(la, lo)
            return np.nan_to_num(z[1:] - z[0])
        return fn

    def height_fn(self, m, fr):
        """Vectorised flying height above ground at map-frame positions (N, 2) for the area search, or None when
        the height cannot follow the terrain (no DEM)."""
        if self.dem is None:
            return None
        takeoff = float(m["alt_takeoff_pt_dem"]) if "alt_takeoff_pt_dem" in m and m["alt_takeoff_pt_dem"] == m["alt_takeoff_pt_dem"] else np.nan
        if not np.isfinite(takeoff):
            # no take-off ground height in the metadata: assume the drone took off at the typical ground height of
            # the search area (median DEM over the square) - much better than ignoring the terrain
            R = self.area_radius_m or 1000.0
            g = np.linspace(-R, R, 41)
            N, E = np.meshgrid(g, g)
            la, lo = fr.ne_to_latlon(np.column_stack([N.ravel(), E.ravel()]))
            z = self.dem.height(la, lo)
            if not np.isfinite(z).any():
                return None
            takeoff = float(np.nanmedian(z))
            self._warn("takeoff_med", "WARNING: no alt_takeoff_pt_dem -> take-off ground = median DEM of the search area.")
        alt = float(m["alt"])

        def fn(ne_map):
            la, lo = fr.ne_to_latlon(np.asarray(ne_map, float).reshape(-1, 2) - self.off)
            z = self.dem.height(la, lo)
            z = np.where(np.isfinite(z), z, np.nanmedian(z) if np.isfinite(z).any() else 0.0)
            return alt + takeoff - z
        return fn

    def locate_area(self, img, m) -> dict:
        """Whole-area search: coarse search -> refusal rule -> precise check of the top-K -> answer."""
        from .area import area_coarse, area_fine
        t = time.perf_counter()
        fr = LocalFrame(float(m["lat_sc"]), float(m["lon_sc"]), self.map.crs)  # origin = search centre
        hfn = self.height_fn(m, fr)
        F_raw = self.frame_from_meta(img, m, ground=None)[0]

        def frame_fn(ne_map):
            # one height model for the coarse search and the precise checks: height above the ground at ne_map
            if ne_map is None or hfn is None:
                return F_raw
            return replace(F_raw, h=float(hfn(np.asarray(ne_map, float).reshape(1, 2))[0]))

        sampler = lambda w: self.map.sample_window(fr, w)  # noqa: E731
        cands, info = area_coarse(frame_fn, sampler, self.off.copy(), self.area_radius_m, height_fn=hfn, **self.coarse_kw)
        rej = _reject.decide([c["score"] for c in cands], self.reject_rule, self.reject_thr)
        res = dict(success=False, candidates=cands, info=info)
        if cands and not (rej["refused"] and self.skip_fine_if_refused):
            res = area_fine(cands, info, frame_fn, sampler, ground_z_fn=self.ground_z_fn(fr), **self.fine_kw)
        info.pop("_F0", None)
        out = dict(status="no_match", lat=np.nan, lon=np.nan, lat_answer=np.nan, lon_answer=np.nan, **rej,
                   score=res.get("dense_score", np.nan), stage="area", decided_by=res.get("decided_by", ""),
                   crop_m=res.get("crop_max_m", np.nan),
                   # coarse pass: pixel size (m) and the height bands (= photo scales) it tried ([] = a single scale)
                   coarse_gsd=info.get("coarse_gsd", np.nan), bands_h=json.dumps(info.get("bands_h", [])),
                   n_coarse=len(cands), n_checked=sum(1 for c in cands if "fine_ok" in c),
                   ms=(time.perf_counter() - t) * 1000, t_map=info.get("t_map", np.nan), t_feat=info.get("t_feat", np.nan),
                   t_coarse=info.get("t_total", np.nan), t_fine=info.get("t_fine", np.nan))
        if "recheck_action" in info:
            out.update(recheck_action=info["recheck_action"], recheck_score=info.get("recheck_score", np.nan),
                       recheck_dist_m=info.get("recheck_dist_m", np.nan))
        # every coarse candidate: [lat, lon, coarse score, fine score, crop m] (fine / crop NaN or inf when not checked)
        cl = []
        for c in cands:
            cla, clo = fr.ne_to_latlon(np.array([[c["ne"][0] - self.off[0], c["ne"][1] - self.off[1]]]))
            cl.append([round(float(cla[0]), 7), round(float(clo[0]), 7), round(float(c.get("score", np.nan)), 4),
                       round(float(c.get("fine_score", np.nan)), 4), round(float(c.get("crop_max_m", np.nan)), 1)])
        out["cands"] = json.dumps(cl)
        if res.get("success"):
            la, lo = fr.ne_to_latlon(np.array([[res["est_n"] - self.off[0], res["est_e"] - self.off[1]]]))
            out.update(lat_answer=float(la[0]), lon_answer=float(lo[0]))
            if rej["refused"]:
                out["status"] = "refused"
            else:
                out.update(status="ok", lat=float(la[0]), lon=float(lo[0]))
        elif rej["refused"]:
            out["status"] = "refused"
        return out

    def locate_near(self, img, m) -> dict:
        """Near mode: one precise whole-picture search in +-search_m around the start point; always answered."""
        from .area import features
        t = time.perf_counter()
        F, cam = self.frame_from_meta(img, m)
        fr = LocalFrame(float(m["lat_sc"]), float(m["lon_sc"]), self.map.crs)  # origin = search centre
        # crop_test=True: in the two-resolution search a doubtful answer (crop spread > 3 x 1 m) re-runs the full search
        d = localize_dense(F, lambda w: self.map.sample_window(fr, w), self.off.copy(), F.h / cam.fx,
                           search_m=self.search_m, max_off_nadir_deg=self.mo, crop_test=True, refine=self.refine,
                           ground_z_fn=self.ground_z_fn(fr), feat=features, **self.near_kw)
        out = dict(status="no_match", lat=np.nan, lon=np.nan, score=d.get("dense_score", np.nan), stage="near",
                   h=F.h, crop_m=d.get("crop_max_m", np.nan), ms=(time.perf_counter() - t) * 1000)
        if "n_blocks" in d:   # tilt refinement diagnostics: blocks used, accepted?, tilt change
            out.update(n_blocks=d.get("n_blocks"), refined=bool(d.get("refined", False)),
                       refine_dev_deg=d.get("refine_dev_deg", np.nan))
        if d.get("success") and "est_n" in d:
            la, lo = fr.ne_to_latlon(np.array([[d["est_n"] - self.off[0], d["est_e"] - self.off[1]]]))
            out.update(status="ok", lat=float(la[0]), lon=float(lo[0]))
        return out

    def locate(self, img, m) -> dict:
        """One photo -> dict (status, lat, lon, ...; see the module docstring)."""
        from ..matching.dense import edge_tag
        out = self.locate_area(img, m) if self.area_radius_m > 0 else self.locate_near(img, m)
        out["edge"] = edge_tag()
        return out
