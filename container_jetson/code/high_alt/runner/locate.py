"""One-call entry point of the pipeline.

    loc = Locator(["map_a.tif", "map_b.tif"], dem_dir="data/dem", area_radius_m=5000)
    out = loc.locate(img16, row)   # row: dict / pandas row with the organisers' metadata columns
    # out["status"]: "ok" (answered: lat, lon) | "refused" (refusal rule; lat/lon empty, the would-be answer is in
    #                lat_answer / lon_answer) | "no_match" (nothing could be matched)

Every photo is corrected from ITS OWN metadata row only (+ the DEM) - no camera calibration, nothing learned from other
photos, so a single frame can be processed on its own:
  camera from the metadata as given (cam_fx/fy/cx/cy + cam_k1/k2/k3/p1/p2 undistort the photo) -> height above ground
  (altitude + take-off ground height - DEM ground height; the raw altitude without a DEM) -> flatten to a north-up nadir
  view (PPT: yaw/pitch/roll + mounting R_BC_PS, undistortion in the same warp) -> CFOG (Sobel 3x3) matching.

Whole-area mode (area_radius_m > 0, the start point may be kilometres off; tested with 5000):
  1. coarse search over the square start +- R (ppt.search.area.area_coarse) -> peaks in coarse-score order
  2. fine stage, the same for every refusal rule (29 Nov 2026; ppt.search.area.area_fine, evidence:
     design_decisions/fine_stage_settings.md): NO re-ranking. winner = coarse rank 1 -> its precise check only (+-60 m
     window, 11 turns -10..10 deg in 2 deg steps; no score bar / crop test to accept it) -> +-250 m re-check,
     always (moves only to a higher-scoring spot that passes the score bar 0.10 + crop test, no margin) -> tilt +
     position refinement (DEM terrain). tile_hscale: every 60 m / 250 m window x max(1, (h / fx) / 7.9 m), i.e. it grows
     with the photo pixel h / fx beyond the Pokhran camera's at 1600 m (h = height above ground of the place checked).
  2b. TILE rule only: height-scale sweep on the single (rank-1) winner (27 Nov 2026; tile-only since 29 Nov 2026): the
     metadata altitude is scaled by f(T) = (T + 273.15) / (288.15 - 0.0065 z_takeoff) for each T in height_temps_c
     (default 10, 20, 30, 40, 50 C); for each the precise check + tilt refinement is repeated at the answer (+-60 m,
     11 turns, DEM ground height). The T with the highest precise score gives the answer and the height the tile
     votes use. relgap / absgap / off: no sweep (height_temps_c ignored, a note is printed).
  3. refusal rule (ppt.search.reject). Default `tile`: tile consensus of the answer (ppt.search.tiles; 3 x 3 tiles each
     searched +-250 m on their own, answer iff the share of tiles that land within 2 sigma is >= 5/9 and at least 5 of the 9 tiles returned a match; code_v6 on, v0-v5 used 4/9). The older gap rules (relgap: (s1 - s2) / s1
     <= 0.227 of the two best coarse scores) are decided before step 2; their refused frames are still located (unless
     skip_fine_if_refused) so the log keeps the would-be answer.
Near mode (area_radius_m = 0, the start point is close): one precise whole-picture search in +-search_m around the start
(ppt.search.pipeline.localize_dense, 11 turn tries walked coarse-to-fine, two-resolution search below ~200 m, tilt
refinement from 300 m up). No coarse candidates there, so the refusal rule does not apply: every estimate is answered.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from high_alt.image_proc.photo.camera import camera_from_meta
from high_alt.map_prep.geo import LocalFrame, open_map
from high_alt.image_proc.photo.geometry import FixedMountAdapter
from high_alt.runner import reject as _reject
from high_alt.runner.area import AREA_COARSE_ROTATIONS, FINE_ROTATIONS, FINE_WINDOW_M, FX_REF, H_SCALE_FROM, RECHECK_MARGIN, h_scaled
from high_alt.runner.pipeline import Frame, finish_from_state, localize_dense
from high_alt.common import fast as _fast

# Problem-statement mounting: image right = UAV left, image down = UAV front (verified on the dev set)
R_BC_PS = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)

HEIGHT_TEMPS_C = (10.0, 20.0, 30.0, 40.0, 50.0)   # air temperatures tried by the height-scale sweep (deg C)


def _jsonable(x):
    """Observability trace: numpy / tuples / NaN -> plain JSON (NaN and inf -> None; strings that hold JSON stay strings)."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if np.isfinite(v) else None
    if x is None or isinstance(x, (int, str)):
        return x
    return str(x)


def height_factor(temp_c: float, z_takeoff: float = 0.0) -> float:
    """Barometric height correction: true height / metadata altitude at air temperature temp_c (deg C) for a take-off
    at z_takeoff m above sea level, assuming the standard lapse rate: (T + 273.15) / (288.15 - 0.0065 z_takeoff)."""
    return (float(temp_c) + 273.15) / (288.15 - 0.0065 * float(z_takeoff))


class Locator:
    def __init__(self, map_paths, dem_dir=None, area_radius_m: float = 0.0, topk: int = 4, area_pool: int = 2,
                 edge_ksize: int = 3, reject_rule: str = _reject.DEFAULT_RULE, reject_thr: float | None = None,
                 skip_fine_if_refused: bool = False, search_m: float = 70.0, map_offset_ne=None,
                 max_off_nadir_deg: float = 60.0, refine: bool = True,
                 height_temps_c=HEIGHT_TEMPS_C, coarse_only: bool = False, no_fine: bool = False,
                 fine_stage: str | None = None, trace: bool = False, map_cache: bool = False, dem_gate: bool = False,
                 fallback_thr: float | None = None, fallback_min_score: float = 0.10, fallback_gate: float = 5 / 9,
                 coarse_temp_max: float | None = 25.0, coarse_centre_temp: float | None = None,
                 frame_time_limit_s: float | None = 25.0):
        """map_paths: map GeoTIFF(s), read as one map at full resolution (shrunk on the fly; no
        pre-shrunk copies, file overviews ignored). dem_dir: Copernicus GLO-30 tiles -> height above the ground
        under the drone (altitude + take-off ground height - DEM ground height) and terrain in the tilt refinement;
        None = the metadata altitude as the height, flat ground. area_radius_m: whole-area mode (0 = near mode).
        topk: coarse candidates that get the precise check. area_pool: pooled coarse fingerprint K (2; only active for
        low frames). edge_ksize: CFOG derivative kernel (3 = sobel3, the default; 5 = sobel5). reject_rule / reject_thr: the
        refusal rule (ppt.search.reject). map_offset_ne: known shift of THIS map vs GPS (m, north/east), default 0.
        search_m: near mode, how far from the start point the drone may be. height_temps_c: air temperatures (deg C)
        of the whole-area height-scale sweep at the answer; () or None = off. coarse_only: whole-area diagnostic, stop after
        the coarse search (no precise check / sweep / refusal): logs the topk coarse peaks (`cands`) for recall@K studies.
        fine_stage: None / "rank1" = winner is coarse rank 1 (default, every rule); "checked" = the old top-K check with
        the score bar + crop test choosing the winner (comparison runs). trace: put a JSON trace of every stage of the frame
        in out["trace"] (observability; scripts/run_frame.py --trace). map_cache: read windows from the hashed pre-shrunk
        copies of each map (ppt.maps.cache; verified by SHA-256 at start, CacheError on any mismatch)."""
        if fine_stage not in (None, "rank1", "checked"):
            raise ValueError(f"fine_stage must be None, 'rank1' or 'checked', got {fine_stage!r}")
        self.fine_stage = fine_stage or "rank1"
        self.trace = bool(trace)
        self.coarse_only = bool(coarse_only)
        # no_fine (28 Nov 2026): NO precise stage. Answer = the best COARSE peak (rank 1, the same winner the precise stage
        # picked by coarse score, but at coarse-grid accuracy, no re-check / refinement / height sweep). Refusal as usual:
        # relgap / absgap on the coarse scores, or tile consensus measured around the coarse peak (tiles.coarse_consensus).
        # topk then only sets how many coarse peaks are logged in `cands` (the answer is rank 1 whatever topk is).
        self.no_fine = bool(no_fine)
        self.height_temps = tuple(float(t) for t in (height_temps_c or ()))
        from high_alt.runner.matching import dense as _dense
        _dense.reset_edge()
        self.edge_cfg = _dense.set_edge(ksize=edge_ksize)
        if reject_rule not in _reject.RULES:
            raise ValueError(f"reject_rule must be one of {_reject.RULES}")
        self.reject_rule, self.reject_thr = reject_rule, reject_thr
        self.skip_fine_if_refused = bool(skip_fine_if_refused)
        self.map_cache = bool(map_cache)
        # FAST cand_fallback (ppt.fast, opt-in): tile bar a fallback candidate (coarse rank 2..topk) must pass (None = the
        # same bar as rank 1) and the precise score it must reach (0.10 = the score bar the re-check already uses)
        self.fallback_thr = fallback_thr
        self.fallback_min_score = float(fallback_min_score)
        # FAST fallback_quick_vote: tile consensus of the quick vote (no sweep) a fallback candidate needs to get the sweep
        self.fallback_gate = float(fallback_gate)
        self.dem_gate = bool(dem_gate)   # DEM 2 height gate (ppt/maps/dem_gate.py); False = the original height rule
        self.map = open_map(map_paths, cache=self.map_cache)
        self.dem = None
        if dem_dir:
            from high_alt.map_prep.dem import DEM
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
        # Fine stage, the same for every refusal rule (29 Nov 2026): winner = coarse rank 1 (no re-ranking), fixed +-60 m
        # window, 11 turns -10..10 deg, +-250 m re-check always (guarded move, no margin), tilt + position refinement.
        self.fine_kw = dict(topk=self.topk, rotations=FINE_ROTATIONS, try_search="c2f", scales=(1.0,), min_score=0.10,
                            # crop limit exactly 3 sigma (tile_hscale; was max(0.5 sigma, 4 photo px))
                            crop_sigma=3.0, crop_px=None, max_off_nadir_deg=self.mo, min_height_m=20.0, recheck_m=250.0,
                            refine=True, recheck_margin=RECHECK_MARGIN, winner=self.fine_stage,
                            # ideaforge_sobel3_tile_hscale: windows x max(1, h / 1600) (same logic, same sizes below 1600 m)
                            h_scale_from=H_SCALE_FROM)
        # height sweep on the single winner: tile rule only (29 Nov 2026)
        self.sweep = bool(self.height_temps) and reject_rule == "tile"
        if self.height_temps and not self.sweep:
            print(f"NOTE: the height sweep is tile rule only; --height-temps ignored with reject rule '{reject_rule}'.",
                  flush=True)
        # near-mode settings as tested (Rajasthan 500, start <= 50 m): 11 turn tries (-10..10 deg, 2 deg steps) coarse-to-fine; turn search at 1 m
        # ground pixel when the photo's own is finer, then the winning turn at full resolution; tilt refinement only
        # from 300 m up (below, a 0.5 deg tilt error is < 3 m)
        self.near_kw = dict(rotations=FINE_ROTATIONS, try_search="c2f", search_gsd=1.0, refine_min_h=300.0)
        # code_v7_fast: coarse_temp_max = 25 C is the DEFAULT (None = off, the code_v6 behaviour): the coarse height bands allow for the
        # barometric (temperature) height error, see
        # ppt.search.area._coarse_search_bands. coarse_temp_max T: bands up to h x f(T) above; coarse_centre_temp T: bands centred on h x f(T).
        self.coarse_temp_max, self.coarse_centre_temp = coarse_temp_max, coarse_centre_temp
        # wall-clock cap per frame (the target device has a hard limit per frame): checked between the stages and passed to the precise
        # check / sweep (no further turn tries, no tilt refinement once late). Past it the frame is "no_match" (cut before the fine stage)
        # or "refused" (cut before the tile vote): never a unverified answer. None / 0 = off.
        self.frame_time_limit_s = float(frame_time_limit_s) if frame_time_limit_s else None
        self._deadline = None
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
        if self.dem_gate:
            # DEM 2 rule (dem_block.DemBlock defaults, DSM, take-off height from the metadata): h = alt - w * dz with
            # dz = ground - take-off; w = 0 below 400 m, 1 from 800 m, or earlier when the terrain differs by >= 12-24 m
            from high_alt.map_prep.dem_gate import RampDemGate
            gate = RampDemGate(dem_type="dsm", e_abs=None, tol=0.015, h_off=400.0, h_full=800.0)

            def fn(ne_map):
                la, lo = fr.ne_to_latlon(np.asarray(ne_map, float).reshape(-1, 2) - self.off)
                z = self.dem.height(la, lo)
                z = np.where(np.isfinite(z), z, np.nanmedian(z) if np.isfinite(z).any() else 0.0)
                dz = z - takeoff
                return alt - gate.weight(alt, dz) * dz
            return fn

        def fn(ne_map):
            la, lo = fr.ne_to_latlon(np.asarray(ne_map, float).reshape(-1, 2) - self.off)
            z = self.dem.height(la, lo)
            z = np.where(np.isfinite(z), z, np.nanmedian(z) if np.isfinite(z).any() else 0.0)
            return alt + takeoff - z
        return fn

    def _frame_fn(self, img, m, fr):
        """(frame_fn, height_fn) for one metadata row: frame_fn(ne_map) = the frame with the height above the ground
        at ne_map (map-frame metres; None = the raw altitude). One height model for the coarse search and the precise
        checks."""
        hfn = self.height_fn(m, fr)
        F_raw = self.frame_from_meta(img, m, ground=None)[0]

        def frame_fn(ne_map):
            if ne_map is None or hfn is None:
                return F_raw
            return replace(F_raw, h=float(hfn(np.asarray(ne_map, float).reshape(1, 2))[0]))
        return frame_fn, hfn

    def _height_sweep(self, img, m, fr, sampler, res, frame_fn, fine_m, turn=None):
        """Height-scale sweep at the answer (module docstring, step 2b). Returns (res, frame_fn, log columns): res with
        the position and precise score of the best temperature, frame_fn of that altitude scale (unchanged when no
        temperature could be matched).
        FAST flags (ppt.fast): sweep_hill = temperatures visited as a hill-climb from 20 C; sweep_narrow = only the turns
        next to `turn` (the turn the fine stage found); sweep_refine_winner = the tilt refinement only for the winning
        temperature (the winner is picked by the precise score, which the refinement does not change)."""
        from high_alt.runner.area import features
        t0 = time.perf_counter()
        z0 = float(m["alt_takeoff_pt_dem"]) if "alt_takeoff_pt_dem" in m and m["alt_takeoff_pt_dem"] == m["alt_takeoff_pt_dem"] else 0.0
        ane = np.array([res["est_n"], res["est_e"]], float)
        gzf = self.ground_z_fn(fr)
        rots = self.fine_kw["rotations"]
        if _fast.ON.get("sweep_narrow") and turn is not None and np.isfinite(turn):
            i = int(np.argmin(np.abs(np.asarray(rots, float) - turn)))
            rots = tuple(rots[max(0, i - 1): i + 2])                # the found turn and its two neighbours (2 deg steps)
        lazy = bool(_fast.ON.get("sweep_refine_winner"))
        got = {}                                                    # T -> (score, f, d, ffn)

        def run(T):
            if T in got:
                return got[T][0]
            f = height_factor(T, z0)
            ffn = self._frame_fn(img, dict(m, alt=float(m["alt"]) * f), fr)[0]
            F = ffn(ane)
            s = np.nan
            d = None
            if np.isfinite(F.h) and F.h >= 20.0:
                sm = h_scaled(fine_m, F.h, fx=F.cam.fx)    # tile_hscale: 60 m x photo-pixel factor at this temperature
                d = localize_dense(F, sampler, tuple(ane), F.h / F.cam.fx, search_m=sm, max_off_nadir_deg=self.mo, deadline=self._deadline,
                                   crop_test=False, rotations=rots, scales=(1.0,), feat=features,
                                   try_search="c2f", refine=not lazy, ground_z_fn=gzf, keep_state=lazy,
                                   defer_refine=lazy)
                if d.get("success"):
                    s = float(d["dense_score"])
            got[T] = (s, f, d, ffn)
            return s

        temps = self.height_temps
        if _fast.ON.get("sweep_hill") and 20.0 in temps:
            order = sorted(temps)
            i0 = order.index(20.0)
            # 20, then 10 and 30; up the ladder only while the next temperature beats the one below it
            run(order[i0])
            if i0 - 1 >= 0:
                run(order[i0 - 1])
            j = i0 + 1
            prev = order[i0]
            while j < len(order):
                run(order[j])
                if not (got[order[j]][0] > got[prev][0]):
                    break
                prev = order[j]
                j += 1
        else:
            for T in temps:
                run(T)
        scores, best = [], None
        for T in temps:                                             # best = first maximum in temperature order (as before)
            if T not in got:
                scores.append([T, round(height_factor(T, z0), 5), None])
                continue
            s, f, d, ffn = got[T]
            scores.append([T, round(f, 5), round(s, 4) if np.isfinite(s) else None])
            if np.isfinite(s) and d is not None and d.get("success") and (best is None or s > best[0]):
                best = (s, T, f, d, ffn)
        hs = dict(height_T=np.nan, height_f=1.0, height_scores=json.dumps(scores), height_nevals=len(got))
        anchor = None
        if best is not None:
            s, T, f, d, ffn = best
            if lazy:                                                # tilt refinement for the winner only
                d = finish_from_state(d, crop=False, refine=True, ground_z_fn=gzf)
            res = dict(res, est_n=float(d["est_n"]), est_e=float(d["est_e"]), dense_score=s)
            frame_fn = ffn
            hs.update(height_T=T, height_f=round(f, 5))
            if "est0_n" in d:                                       # the winner's precise-check position + turn
                anchor = (np.array([d["est0_n"], d["est0_e"]], float), float(d["dense_rot"]))
        got.clear()
        hs["t_height"] = time.perf_counter() - t0
        hs["_anchor"] = anchor
        return res, frame_fn, hs

    def _try_fallback(self, img, m, fr, sampler, c, k, F0, coarse_gsd, frame_fn0, fine_m, tried):
        """FAST cand_fallback: the rank-1 chain on coarse candidate c (rank k + 1): precise check, +-250 m re-check, tilt
        refinement, height sweep, tile vote. Returns (log dict, adopted tuple or None). adopted = (res, frame_fn, hs,
        tile, rej, info_k) when c passes the tile bar and the score bar. `tried`: answers already refused, as
        [(n, e, tol_m)]; a candidate whose answer lands within tol of one of them is not voted again (same place)."""
        from high_alt.runner.area import area_fine
        from high_alt.common.scoring import ps_sigma
        log = dict(rank=k + 1, coarse_score=round(float(c.get("score", np.nan)), 4))
        info_k = {"_F0": F0, "coarse_gsd": coarse_gsd}
        res_k = area_fine([c], info_k, frame_fn0, sampler, ground_z_fn=self.ground_z_fn(fr), **self.fine_kw)
        info_k.pop("_F0", None)
        if not res_k.get("success"):
            log["result"] = "no_estimate"
            return log, None
        est = np.array([res_k["est_n"], res_k["est_e"]], float)
        Fk = frame_fn0(est)
        tol = 2.0 * float(ps_sigma(Fk.h, Fk.cam.fx)) if np.isfinite(Fk.h) else 0.0
        for (n0, e0, t0) in tried:
            if np.hypot(est[0] - n0, est[1] - e0) <= max(tol, t0):
                log.update(result="same_place_as_refused", est=[round(float(est[0]), 1), round(float(est[1]), 1)])
                return log, None
        tried.append((float(est[0]), float(est[1]), tol))
        from high_alt.runner.tiles import answer_consensus
        frame_fn = frame_fn0
        hs = dict(height_T=np.nan, height_f=1.0, height_scores="[]", t_height=np.nan)
        anchor = None
        wf = info_k.get("winner_final", {})
        turn = wf.get("fine_rot", np.nan)
        if not np.isfinite(turn):
            turn = wf.get("turn_rot", np.nan)
        if self.sweep and _fast.ON.get("fallback_quick_vote"):
            # QUICK vote first: the height the precise check used (no sweep), anchored at the precise check's own
            # position + turn (before the tilt refinement) when known -> no new precise check. Below the gate: rejected
            # without paying for the sweep.
            tq = time.perf_counter()
            qe = wf.get("est", (np.nan, np.nan))
            qa = ((np.array(qe, float), float(turn)) if np.all(np.isfinite(qe)) and np.isfinite(turn) else None)
            quick = answer_consensus(frame_fn0, sampler, (res_k["est_n"], res_k["est_e"]), fine_m,
                                     self.fine_kw["rotations"], max_off_nadir_deg=self.mo, anchor=qa)
            log.update(quick_tile_cons=round(float(quick["tile_cons"]), 3), quick_tile_n=int(quick["tile_n"]),
                       t_quick=round(time.perf_counter() - tq, 3))
            if not quick["tile_cons"] >= self.fallback_gate - 1e-9:
                log.update(result="quick_vote_below_gate", est=[round(float(est[0]), 1), round(float(est[1]), 1)],
                           fine_score=round(float(res_k.get("dense_score", np.nan)), 4)
                           if np.isfinite(res_k.get("dense_score", np.nan)) else None)
                return log, None
        if self.sweep:
            res_k, frame_fn, hs = self._height_sweep(img, m, fr, sampler, res_k, frame_fn0, fine_m, turn=turn)
            anchor = hs.pop("_anchor", None)
        tt = time.perf_counter()
        tile = answer_consensus(frame_fn, sampler, (res_k["est_n"], res_k["est_e"]), fine_m, self.fine_kw["rotations"],
                                max_off_nadir_deg=self.mo, anchor=anchor if _fast.ON.get("tile_reanchor") else None)
        tile["t_tile"] = time.perf_counter() - tt
        thr = self.fallback_thr if self.fallback_thr is not None else self.reject_thr
        rej = _reject.decide(tile["tile_cons"], "tile", thr)
        score = float(res_k.get("dense_score", np.nan))
        score_ok = bool(np.isfinite(score) and score >= self.fallback_min_score)
        log.update(fine_score=round(score, 4) if np.isfinite(score) else None, tile_cons=round(float(tile["tile_cons"]), 3),
                   tile_n=int(tile["tile_n"]), est=[round(float(res_k["est_n"]), 1), round(float(res_k["est_e"]), 1)],
                   height_T=hs.get("height_T"))
        if rej["refused"] or not score_ok:
            log["result"] = "refused" if rej["refused"] else "below_score_bar"
            return log, None
        log["result"] = "answered"
        tile["tile_votes"] = json.dumps(tile["tile_votes"])
        return log, (res_k, frame_fn, hs, tile, rej, info_k)

    def locate_area(self, img, m) -> dict:
        """Whole-area search: coarse search -> (gap rules: refusal) -> fine stage (coarse rank 1 refined, +-250 m
        re-check, tilt refinement) -> (tile rule: height sweep on the winner, then tile consensus = refusal) -> answer."""
        from high_alt.runner.area import area_coarse, area_fine
        from high_alt.runner.pipeline import FLAT_CACHE
        FLAT_CACHE.reset()          # FAST tmpl_cache: the frame side is cached per photo only
        t = time.perf_counter()
        deadline = t + self.frame_time_limit_s if self.frame_time_limit_s else None
        self._deadline = deadline
        late = lambda: deadline is not None and time.perf_counter() > deadline  # noqa: E731
        timeout = ""                # stage after which the time cap stopped this frame ("" = not stopped)
        fr = LocalFrame(float(m["lat_sc"]), float(m["lon_sc"]), self.map.crs)  # origin = search centre
        frame_fn, hfn = self._frame_fn(img, m, fr)
        frame_fn0 = frame_fn        # before the height sweep replaces it (fallback candidates start from the metadata height)
        sampler = lambda w: self.map.sample_window(fr, w)  # noqa: E731
        tkw = {}
        if self.coarse_temp_max is not None or self.coarse_centre_temp is not None:   # f(T) from this frame's take-off height
            zt = float(m["alt_takeoff_pt_dem"]) if "alt_takeoff_pt_dem" in m and m["alt_takeoff_pt_dem"] == m["alt_takeoff_pt_dem"] else 0.0
            if self.coarse_temp_max is not None:
                tkw["temp_up"] = float(np.log(height_factor(self.coarse_temp_max, zt)))
            if self.coarse_centre_temp is not None:
                tkw["temp_shift"] = float(np.log(height_factor(self.coarse_centre_temp, zt)))
        cands, info = area_coarse(frame_fn, sampler, self.off.copy(), self.area_radius_m, height_fn=hfn, **self.coarse_kw, **tkw)
        relgap = _reject.coarse_stat([c["score"] for c in cands], "relgap")   # always logged (diagnostics)
        coarse_rule = self.reject_rule in _reject.COARSE_RULES
        rej = (_reject.decide([c["score"] for c in cands], self.reject_rule, self.reject_thr) if coarse_rule else
               dict(reject_rule=self.reject_rule, reject_stat=np.nan, reject_thr=_reject.threshold(self.reject_rule,
                                                                                                    self.reject_thr),
                    refused=False))
        res = dict(success=False, candidates=cands, info=info)
        if late() and not self.coarse_only:
            timeout = "coarse"
        if self.no_fine and cands and not self.coarse_only:
            c0 = cands[0]
            res = dict(success=True, candidates=cands, info=info, est_n=float(c0["ne"][0]), est_e=float(c0["ne"][1]),
                       dense_score=float(c0["score"]), crop_max_m=np.nan, decided_by="coarse_rank1", coarse_rot=float(c0["rot"]))
        elif cands and not self.coarse_only and not timeout and not (rej["refused"] and self.skip_fine_if_refused and coarse_rule):
            res = area_fine(cands, info, frame_fn, sampler, ground_z_fn=self.ground_z_fn(fr), deadline=deadline, **self.fine_kw)
            if late():
                timeout = "fine"
        F0 = info.pop("_F0", None)
        # base precise-check window (60 m); the sweep and the tile re-anchor scale it with their own height (h_scaled)
        fine_m = FINE_WINDOW_M
        hs = dict(height_T=np.nan, height_f=1.0, height_scores="[]", t_height=np.nan)
        anchor_ = None
        if self.sweep and res.get("success") and not self.no_fine and not timeout:   # tile rule only: sweep on the single winner
            wf_ = info.get("winner_final", {})
            turn_ = wf_.get("fine_rot", np.nan)
            if not np.isfinite(turn_):
                turn_ = wf_.get("turn_rot", np.nan)
            res, frame_fn, hs = self._height_sweep(img, m, fr, sampler, res, frame_fn, fine_m, turn=turn_)
            anchor_ = hs.pop("_anchor", None)
            if late():
                timeout = "sweep"
        tile = dict(tile_cons=np.nan, tile_n=0)
        if self.reject_rule == "tile" and res.get("success"):
            from high_alt.runner.tiles import answer_consensus, coarse_consensus
            tt = time.perf_counter()
            if timeout:             # out of time: no tile vote, so no unverified answer: refused
                tile = dict(tile_cons=0.0, tile_n=0, tile_votes=[])
            elif self.no_fine:
                tile = coarse_consensus(frame_fn, sampler, (res["est_n"], res["est_e"]), res["coarse_rot"], max_off_nadir_deg=self.mo)
            else:
                tile = answer_consensus(frame_fn, sampler, (res["est_n"], res["est_e"]), fine_m, self.fine_kw["rotations"],
                                        max_off_nadir_deg=self.mo,
                                        anchor=anchor_ if _fast.ON.get("tile_reanchor") else None)
            tile["t_tile"] = time.perf_counter() - tt
            rej = _reject.decide(tile["tile_cons"], "tile", self.reject_thr)
            tile["tile_votes"] = json.dumps(tile["tile_votes"])
        # FAST cand_fallback (opt-in): rank 1 refused by the tile vote -> ranks 2..topk, in coarse order, the same chain;
        # the first that passes is answered. Frames that rank 1 answers are not touched.
        info_w, answer_rank, fb_log, t_fb = info, 1, [], np.nan
        tile_cons_r1 = tile.get("tile_cons", np.nan)
        if (_fast.ON.get("cand_fallback") and self.reject_rule == "tile" and not self.no_fine and not self.coarse_only
                and rej.get("refused") and len(cands) > 1 and not timeout and not late()):
            tf0 = time.perf_counter()
            tried = []
            if res.get("success"):
                from high_alt.common.scoring import ps_sigma
                F1 = frame_fn(np.array([res["est_n"], res["est_e"]], float))
                tried.append((float(res["est_n"]), float(res["est_e"]),
                              2.0 * float(ps_sigma(F1.h, F1.cam.fx)) if np.isfinite(F1.h) else 0.0))
            for k in range(1, min(self.topk, len(cands))):
                log_k, got = self._try_fallback(img, m, fr, sampler, cands[k], k, F0, info.get("coarse_gsd", np.nan),
                                                frame_fn0, fine_m, tried)
                fb_log.append(log_k)
                if got is not None:
                    res_k, frame_fn, hs, tile, rej, info_w = got
                    res = dict(res_k, decided_by=f"fallback_rank{k + 1}")
                    answer_rank = k + 1
                    break
            t_fb = time.perf_counter() - tf0
        out = dict(status="no_match", lat=np.nan, lon=np.nan, lat_answer=np.nan, lon_answer=np.nan, **rej,
                   score=res.get("dense_score", np.nan), stage="area", decided_by=res.get("decided_by", ""),
                   crop_m=res.get("crop_max_m", np.nan),
                   # coarse pass: pixel size (m) and the height bands (= photo scales) it tried ([] = a single scale)
                   coarse_gsd=info.get("coarse_gsd", np.nan), bands_h=json.dumps(info.get("bands_h", [])),
                   n_coarse=len(cands), n_checked=sum(1 for c in cands if "fine_ok" in c),
                   ms=(time.perf_counter() - t) * 1000, t_map=info.get("t_map", np.nan), t_feat=info.get("t_feat", np.nan),
                   t_coarse=info.get("t_total", np.nan), t_fine=info.get("t_fine", np.nan), relgap_stat=relgap, timeout=timeout, **hs, **tile)
        if "recheck_action" in info_w:
            out.update(recheck_action=info_w["recheck_action"], recheck_score=info_w.get("recheck_score", np.nan),
                       recheck_dist_m=info_w.get("recheck_dist_m", np.nan))
        # FAST columns: which coarse rank was answered (1 = as before), the fallback tries, the cache use
        out.update(answer_rank=answer_rank, tile_cons_rank1=tile_cons_r1, fallback=json.dumps(_jsonable(fb_log)),
                   t_fallback=t_fb, n_fallback=len(fb_log))
        if _fast.ON.get("tmpl_cache"):
            out.update(FLAT_CACHE.stats())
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
        if self.coarse_only:
            out["status"] = "coarse_only"
        # observability columns (29 Nov 2026): winner, re-check, refinement and flying height in flat CSV columns
        wp, wf, rf = info_w.get("winner_pre_recheck", {}), info_w.get("winner_final", {}), info_w.get("refine", {})
        h_ans = np.nan
        if res.get("success"):
            from high_alt.common.scoring import ps_sigma
            Fa = frame_fn(np.array([res["est_n"], res["est_e"]], float))
            h_ans = float(Fa.h)
            out["sigma_m"] = float(ps_sigma(float(m["alt"]), Fa.cam.fx))
        out.update(fine_stage=self.fine_stage, h_answer=h_ans,
                   winner_coarse_rank=wf.get("coarse_rank", np.nan), winner_source=wf.get("source", ""),
                   fine_score_pre_recheck=wp.get("fine_score", np.nan), fine_rot=wp.get("fine_rot", np.nan),
                   refine_accepted=rf.get("accepted", np.nan), refine_refined=rf.get("refined", np.nan),
                   refine_shift_m=rf.get("shift_m", np.nan), refine_n_blocks=rf.get("n_blocks", np.nan),
                   refine_dev_deg=rf.get("dev_deg", np.nan), recheck_near_m=info.get("recheck_near_m", np.nan),
                   recheck_crop_m=info_w.get("recheck_crop_m", np.nan),
                   # tile_hscale: the windows actually used (m)
                   recheck_m=info_w.get("recheck_m", np.nan), fine_window_m=res.get("fine_search_m", np.nan),
                   crop_limit_m=res.get("crop_limit_m", np.nan))             # 3 sigma (tile_hscale)
        if answer_rank > 1:
            out["winner_coarse_rank"] = answer_rank - 1      # 0-based coarse rank, as for rank 1
        if self.trace:
            out["trace"] = json.dumps(_jsonable(dict(
                meta={k: m[k] for k in ("alt", "alt_takeoff_pt_dem", "yaw", "pitch", "roll", "cam_fx", "cam_fy",
                                         "lat_sc", "lon_sc") if k in m},
                settings=dict(reject_rule=self.reject_rule, fine_stage=self.fine_stage, sweep=self.sweep,
                              height_temps=self.height_temps, topk=self.topk, edge=self.edge_cfg,
                              fine_window_base_m=fine_m, h_scale_from=H_SCALE_FROM, fx_ref=FX_REF,
                              fine_window_m=res.get("fine_search_m"), area_radius_m=self.area_radius_m, no_fine=self.no_fine),
                refusal=dict(rej, relgap=relgap),
                coarse={k: v for k, v in info.items() if not k.startswith("_") and k not in
                        ("refine", "winner_pre_recheck", "winner_final") and not k.startswith("recheck")},
                candidates=[{k: v for k, v in c.items() if not k.startswith("_")} for c in cands],
                winner_pre_recheck=wp, recheck={k: v for k, v in info_w.items() if k.startswith("recheck")},
                winner_final=wf, refine=rf, height_sweep=hs, tile=tile,
                fallback=dict(answer_rank=answer_rank, tile_cons_rank1=tile_cons_r1, tries=fb_log, t_fallback=t_fb),
                answer=dict(est_n=res.get("est_n"), est_e=res.get("est_e"), lat=out.get("lat_answer"),
                            lon=out.get("lon_answer"), h=h_ans, status=out["status"], decided_by=out["decided_by"]),
                timing=dict(ms=out["ms"], t_map=out["t_map"], t_feat=out["t_feat"], t_coarse=out["t_coarse"],
                            t_fine=out["t_fine"], t_height=hs.get("t_height"), t_tile=tile.get("t_tile")))))
        return out

    def locate_near(self, img, m) -> dict:
        """Near mode: one precise whole-picture search in +-search_m around the start point; always answered."""
        from high_alt.runner.area import features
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
        from high_alt.runner.matching.dense import edge_tag
        out = self.locate_area(img, m) if self.area_radius_m > 0 else self.locate_near(img, m)
        out["edge"] = edge_tag()
        out["map_cache"] = self.map_cache
        out["map_levels"] = json.dumps(self.map.level_usage(reset=True))   # windows read per map pixel size (m)
        return out
