"""Precise whole-picture search of one flattened frame against the map (used by the near mode and by the precise checks
of the whole-area mode), plus the tilt / position refinement of an answer.

Coordinates: the reference map has its own local frame (N, E metres); prior_ne is where we think the UAV is in that
frame. Results report the estimated UAV position in that frame.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

from high_alt.image_proc.photo.camera import Camera
from high_alt.image_proc.photo.geometry import ground_to_pixel
from high_alt.image_proc.photo.rectify import Window, footprint_window, rectify

# agreeing blocks needed for the tilt refinement (code_v6: 18 = half of the 6 x 6 lattice; v0-v5: 15) (env PPT_REFINE_MIN_BLOCKS for experiments)
_REFINE_MIN_BLOCKS = int(os.environ.get("PPT_REFINE_MIN_BLOCKS", "18"))


@dataclass
class Frame:
    img: np.ndarray
    cam: Camera
    att: tuple            # observed attitude in the adapter's convention (yaw, pitch, roll) deg
    h: float              # altitude above ground used for rectification (m)
    adapter: object       # geometry.FixedMountAdapter (problem-statement mounting)


class FlatCache:
    """FAST tmpl_cache (ideaforge_sobel3_tile_cache): the frame side of every check, computed once per photo.

    Flattened at gsd = h / fx, output pixel (col, row) has the ground point h * ((col - col0) / fx, -(row - row0) / fx, 1)
    (NED, relative to the drone): its camera ray, and so the source pixel, does not depend on h. The footprint window in
    pixels, the 60 deg off-nadir mask (radius fx * tan 60 px) and the drone pixel do not depend on h either. So the
    flattened frame is the SAME picture for the coarse search, the precise check, the re-check, every height-sweep
    temperature, the tile votes and every fallback candidate (they only differ in h, i.e. in the MAP window's pixel size
    and place). This cache keeps that picture and every turned copy of it with its CFOG features; only the map side
    (window read, map CFOG, map FFTs) is computed per check.

    Guards (else the normal computation runs): gsd must be h / fx (rel. 1e-9), no boresight, and the footprint window of
    the call must have the cached window's pixel size and drone pixel (1e-6 px). Answers equal the uncached code up to
    float rounding (the window/remap coordinates are computed from h-scaled metres)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.key, self.win, self.q, self.qmask, self.turns = None, None, None, None, {}
        self.hits = self.misses = self.turn_hits = self.turn_misses = 0

    @staticmethod
    def _key(frame: Frame, R, max_off_nadir_deg):
        c = frame.cam
        cam = (getattr(c, "model", ""), c.width, c.height, float(c.fx), float(c.fy), float(c.cx), float(c.cy),
               tuple(float(v) for v in np.ravel(getattr(c, "dist", ()))))
        return (id(frame.img), frame.img.shape, cam, np.asarray(R, float).tobytes(), float(max_off_nadir_deg))

    def flat(self, frame: Frame, gsd: float, max_off_nadir_deg: float, R_bore=None):
        """(q, qmask, win, from_cache) of the frame flattened at gsd (cached when the guards hold)."""
        R = frame.adapter.R_nc(*frame.att, R_bore)
        win = footprint_window(frame.cam, R, frame.h, gsd, max_off_nadir_deg)
        ok = (R_bore is None and frame.h > 0 and abs(gsd * frame.cam.fx / frame.h - 1.0) < 1e-9)
        if ok:
            key = self._key(frame, R, max_off_nadir_deg)
            w = self.win
            if (key == self.key and w is not None and (w.width, w.height) == (win.width, win.height)
                    and abs(w.col0 - win.col0) < 1e-6 and abs(w.row0 - win.row0) < 1e-6):
                self.hits += 1
                return self.q, self.qmask, win, True
        q, qmask = rectify(frame.img, frame.cam, R, frame.h, win, max_off_nadir_deg)
        qmask &= (q > 0) if q.ndim == 2 else (q.max(-1) > 0)
        if ok:
            self.misses += 1
            q.setflags(write=False)              # shared by every check of the photo: nothing may change it in place
            self.key, self.win, self.q, self.qmask, self.turns = key, win, q, qmask, {}
        return q, qmask, win, False

    def turn_store(self, q):
        """The turn dict (rot, scale, feature settings) -> (turned q, mask, CFOG) for q, or None if q is not the cached one."""
        return self.turns if (q is not None and q is self.q) else None

    def stats(self) -> dict:
        return dict(flat_hits=self.hits, flat_misses=self.misses, turn_hits=self.turn_hits, turn_misses=self.turn_misses)


FLAT_CACHE = FlatCache()


def _cache_on() -> bool:
    from high_alt.common import fast as _fast
    return bool(_fast.ON.get("tmpl_cache"))


def flat_frame(frame: Frame, gsd: float, max_off_nadir_deg: float = 60.0, R_bore=None):
    """Flattened frame at gsd -> (q, qmask, win). Through FLAT_CACHE when tmpl_cache is on (same numbers)."""
    if _cache_on():
        q, qm, win, _ = FLAT_CACHE.flat(frame, gsd, max_off_nadir_deg, R_bore)
        return q, qm, win
    R = frame.adapter.R_nc(*frame.att, R_bore)
    win = footprint_window(frame.cam, R, frame.h, gsd, max_off_nadir_deg)
    q, qmask = rectify(frame.img, frame.cam, R, frame.h, win, max_off_nadir_deg)
    qmask &= (q > 0) if q.ndim == 2 else (q.max(-1) > 0)
    return q, qmask, win


def turned_features(q, qmask, uav_px, rot, sc, feat, n_orient=9, sigma_grad=1.0, sigma_space=2.5):
    """(turned q, turned mask, CFOG) of the flattened frame; cached per (turn, scale, feature settings) when q is the
    cached flattened frame (tmpl_cache). The same calls as match_dense's tries, so the same numbers."""
    from high_alt.runner.matching.dense import _turn, cfog
    feat = feat or cfog
    store = FLAT_CACHE.turn_store(q) if _cache_on() else None
    key = (round(float(rot), 9), round(float(sc), 9), id(feat), int(n_orient), float(sigma_grad), float(sigma_space),
           round(float(uav_px[0]), 6), round(float(uav_px[1]), 6))
    if store is not None and key in store:
        FLAT_CACHE.turn_hits += 1
        return store[key]
    qq, mm = _turn(q, qmask, uav_px, rot, sc)
    Q = feat(qq, mm, n_orient, sigma_grad, sigma_space)
    if store is not None:
        FLAT_CACHE.turn_misses += 1
        store[key] = (qq, mm, Q)
    return qq, mm, Q


def cfog_default():
    from high_alt.runner.matching.dense import cfog
    return cfog


def reference_window(frame: Frame, prior_ne, gsd, search_m, max_off_nadir_deg, R_bore=None) -> Window:
    """Map-frame window covering the (observed-attitude) footprint around the prior, plus margin."""
    R = frame.adapter.R_nc(*frame.att, R_bore)
    w = footprint_window(frame.cam, R, frame.h, gsd, max_off_nadir_deg, margin_m=search_m, include_uav=True)
    return w.shifted(-prior_ne[0], -prior_ne[1])


def localize_dense(frame: Frame, ref_sampler, prior_ne, gsd: float, search_m: float = 30.0,
                   max_off_nadir_deg: float = 60.0, ref_cache: dict | None = None, rotations=(0.0,),
                   scales=(1.0,), R_bore=None, crop_test: bool = False, refine: bool = False,
                   ground_z_fn=None, refine_prior_deg: float = 3.0, refine_max_dev_deg: float = 4.0,
                   crop_later: bool = False, try_search: str = "grid", refine_min_h: float = 0.0,
                   deadline: float | None = None, keep_state: bool = False, defer_refine: bool = False,
                   **dense_kw) -> dict:
    """Whole-picture search (ppt.matching.dense, CFOG edge directions): slide the flattened frame over the map
    window and take the best-scoring position. Works where point matchers find too few shared spots
    (plain scrub, heat vs daylight). Returns dict(est_n, est_e, dense_score, dense_ratio, success).
    crop_later=True (with crop_test off): keep what the crop test needs in out["_crop_args"] so the caller can run
    it later only if this answer matters (crop_from_state). try_search: "grid" (every turn x scale try) or "c2f"
    (coarse-to-fine walk over the same tries, ppt.matching.dense._c2f_order)."""
    from high_alt.runner.matching.dense import crop_consistency, match_dense
    search_gsd = dense_kw.pop("search_gsd", None)
    if search_gsd and gsd < 0.9 * float(search_gsd) and ref_cache is None:
        # TWO-RESOLUTION search (speed, 2026-11-09 night): at low altitude the photo's ground pixel is fine (0.5 m at
        # 100 m) and the fixed metre search margin costs many pixels (late frames on the Jetson-like run were the low
        # ones). 1) every turn try + the crop test at search_gsd over the whole window (crop limits are metres);
        # 2) the winning turn only, at the photo's own resolution, in a small window around that answer -> precise
        # position and fine score.
        common = dict(max_off_nadir_deg=max_off_nadir_deg, R_bore=R_bore, ground_z_fn=ground_z_fn,
                      refine_prior_deg=refine_prior_deg, refine_max_dev_deg=refine_max_dev_deg, refine_min_h=refine_min_h,
                      deadline=deadline)
        c = localize_dense(frame, ref_sampler, prior_ne, float(search_gsd), search_m=search_m, rotations=rotations,
                           scales=scales, crop_test=crop_test, refine=False, crop_later=crop_later,
                           try_search=try_search, **common, **dense_kw)
        if not c.get("success"):
            return c
        # DOUBTFUL coarse answer (crop spread > 3 m at search_gsd; true dev answers: <= 3.2 m at p99) -> run the FULL
        # original search for this photo (every turn at full resolution, whole window): doubtful photos behave exactly
        # as without the speed-up; ~2% of dev answers take this path.
        if crop_test is not False and crop_test is not None and c.get("crop_max_m", 0.0) > 3.0 * float(search_gsd) and not (
                deadline is not None and time.perf_counter() > deadline):
            full = localize_dense(frame, ref_sampler, prior_ne, gsd, search_m=search_m, rotations=rotations,
                                  scales=scales, crop_test=crop_test, refine=refine, crop_later=crop_later,
                                  try_search=try_search, **common, **dense_kw)
            full["search_gsd"], full["full_fallback"] = float(search_gsd), True
            return full
        fine_m = 3.0 * float(search_gsd) + 5.0
        f = localize_dense(frame, ref_sampler, (c["est_n"], c["est_e"]), gsd, search_m=fine_m,
                           rotations=(c["dense_rot"],), scales=(c["dense_scale"],), crop_test=False, refine=refine,
                           try_search="grid", **common, **dense_kw)
        out = dict(c)
        out["search_gsd"] = float(search_gsd)
        if f.get("success") and np.hypot(f["est_n"] - c["est_n"], f["est_e"] - c["est_e"]) <= fine_m:
            for k in ("est_n", "est_e", "dense_score", "refined", "refine_dev_deg", "refine_rms_px",
                      "refine_rms_fixed_px", "refined_h", "n_blocks", "est_ppt_n", "est_ppt_e"):
                if k in f:
                    out[k] = f[k]
            out["coarse_score"] = c["dense_score"]
        return out
    if ref_cache is not None and "win" in ref_cache:
        ref_win, ref_img, ref_valid = ref_cache["win"], ref_cache["img"], ref_cache["valid"]
    else:
        ref_win = reference_window(frame, prior_ne, gsd, search_m, max_off_nadir_deg, R_bore)
        ref_img, ref_valid = ref_sampler(ref_win)
        if ref_cache is not None:
            ref_cache.update(win=ref_win, img=ref_img, valid=ref_valid)
    R = frame.adapter.R_nc(*frame.att, R_bore)
    q, qmask, win = flat_frame(frame, gsd, max_off_nadir_deg, R_bore)   # FAST tmpl_cache: once per photo
    out = dict(method="ppt", matcher="dense", success=False)
    # map-side features + FFTs ONCE per photo, shared by the search, the crop test and the block matches (they each
    # recomputed them before: ~6% of the time; same numbers)
    dense_kw = dict(dense_kw)
    if np.any(ref_valid) and "Rdesc" not in dense_kw:
        from high_alt.runner.matching.dense import RefFFT, cfog
        f = dense_kw.get("feat") or cfog
        dense_kw["Rdesc"] = f(ref_img, ref_valid, dense_kw.get("n_orient", 9),
                              float(np.hypot(dense_kw.get("sigma_grad", 1.0), dense_kw.get("ref_blur", 0.0))),
                              dense_kw.get("sigma_space", 2.5))
        dense_kw["ref_fft"] = RefFFT(dense_kw["Rdesc"], ref_valid)
    turned = None
    if _cache_on() and FLAT_CACHE.turn_store(q) is not None:   # FAST tmpl_cache: turned copies + CFOG once per photo
        _f, _no, _sg, _ss = (dense_kw.get("feat") or cfog_default(), dense_kw.get("n_orient", 9),
                             dense_kw.get("sigma_grad", 1.0), dense_kw.get("sigma_space", 2.5))
        turned = lambda rot, sc: turned_features(q, qmask, win.origin_px, rot, sc, _f, _no, _sg, _ss)  # noqa: E731
    m = match_dense(q, qmask, ref_img, ref_valid, win.origin_px, rotations, scales, search=try_search,
                    deadline=deadline, turned=turned, **dense_kw)
    late = lambda: deadline is not None and time.perf_counter() > deadline  # noqa: E731
    if m is None:
        return out
    est = ref_win.px_to_ne(m["uav_ref_px"])[0]
    out.update(est_n=float(est[0]), est_e=float(est[1]), dense_score=m["score"], dense_ratio=m["ratio"],
               dense_rot=m["rot"], dense_scale=m["scale"], dense_second=m["second"], success=True)
    if len(m.get("tries", ())) > 1:  # every turn/scale try: (rot, scale, score, dn, de metres from the answer)
        t = np.array(m["tries"], float)
        dne = ref_win.px_to_ne(t[:, 3:5]) - est[None]
        out["dense_tries"] = [(float(a), float(b), round(float(c), 4), round(float(n), 1), round(float(e), 1))
                              for (a, b, c), (n, e) in zip(t[:, :3], dne)]
    if crop_test is not False and crop_test is not None and not (
            not isinstance(crop_test, bool) and m["score"] < float(crop_test)):
        # do 4 overlapping parts of the frame land in the same place? (metres). crop_test may be a score threshold:
        # then the (costly) test runs only for answers that pass it.
        if late():                 # no time left to verify
            out.update(crop_max_m=np.inf, crop_med_m=np.inf, out_of_time=True)
        else:
            mx, md = crop_consistency(q, qmask, ref_img, ref_valid, win.origin_px, m, **dense_kw)
            out.update(crop_max_m=mx * gsd, crop_med_m=md * gsd)
    elif crop_later:
        out["_crop_args"] = (q, qmask, ref_img, ref_valid, win.origin_px, m, dense_kw, gsd)
    # position of the precise match BEFORE the tilt refinement (new key, observability + tile re-anchor)
    out["est0_n"], out["est0_e"] = out["est_n"], out["est_e"]
    # FAST (ideaforge_newprep_fast): everything the refinement / crop test of this answer needs, kept so it can be run later
    # from the SAME map window + features (finish_from_state) instead of reading the window and recomputing them
    state = dict(frame=frame, q=q, qmask=qmask, ref_img=ref_img, ref_valid=ref_valid, win=win, ref_win=ref_win, R=R,
                 m=m, dense_kw=dense_kw, gsd=gsd)
    if keep_state:
        out["_state"] = state
    # refine_min_h: skip the tilt refinement below this height - a 0.5 deg tilt error moves the answer by
    # h * 0.0087 (< 3 m below 300 m vs sigma >= 8 m) and the 36 block searches were ~45% of the time
    if refine and not defer_refine and frame.h >= refine_min_h and not late():  # tilt + position from block matches (out of time: skip)
        _refine_from_state(out, state, ground_z_fn, refine_prior_deg, refine_max_dev_deg)
    return out


def _refine_from_state(out, st, ground_z_fn, refine_prior_deg, refine_max_dev_deg):
    """Tilt + position refinement of the answer in `out` from its saved state (the code that used to be inline)."""
    from high_alt.runner.matching.dense import block_matches
    fp, rp = block_matches(st["q"], st["qmask"], st["ref_img"], st["ref_valid"], st["win"].origin_px, st["m"],
                           local_px=16, **st["dense_kw"])
    out["n_blocks"] = int(len(fp))
    if len(fp) >= _REFINE_MIN_BLOCKS:
        frame, R = st["frame"], st["R"]
        uv, _ = ground_to_pixel(st["win"].px_to_ne(fp), frame.cam, R, frame.h)
        out["corr_src_px"], out["corr_ground_ne"] = uv, st["ref_win"].px_to_ne(rp)
        _refine_answer(out, frame, ground_z_fn, refine_prior_deg, refine_max_dev_deg)


def finish_from_state(out, crop: bool = False, refine: bool = True, ground_z_fn=None, refine_prior_deg: float = 3.0,
                      refine_max_dev_deg: float = 4.0, refine_min_h: float = 0.0) -> dict:
    """Run the crop test and / or the tilt refinement of a localize_dense(..., keep_state=True) answer later, from the
    same map window, flattened frame and features (nothing is re-read or recomputed). Same numbers as a new
    localize_dense call with the answer's own turn / scale as the only try. Returns a copy of `out`."""
    from high_alt.runner.matching.dense import crop_consistency
    st = out["_state"]
    o = {k: v for k, v in out.items() if k not in ("_state", "_crop_args")}
    if crop:
        mx, md = crop_consistency(st["q"], st["qmask"], st["ref_img"], st["ref_valid"], st["win"].origin_px, st["m"],
                                  **st["dense_kw"])
        o.update(crop_max_m=mx * st["gsd"], crop_med_m=md * st["gsd"])
    if refine and st["frame"].h >= refine_min_h:
        _refine_from_state(o, st, ground_z_fn, refine_prior_deg, refine_max_dev_deg)
    return o


def crop_from_state(out: dict) -> dict:
    """Run the deferred crop test of a localize_dense(..., crop_later=True) answer (updates and returns out)."""
    from high_alt.runner.matching.dense import crop_consistency
    args = out.pop("_crop_args", None)
    if args is not None:
        q, qmask, ref_img, ref_valid, origin, m, kw, gsd = args
        mx, md = crop_consistency(q, qmask, ref_img, ref_valid, origin, m, **kw)
        out.update(crop_max_m=mx * gsd, crop_med_m=md * gsd)
    return out


def _refine_answer(res, frame, ground_z_fn, prior_deg, max_dev_deg, min_gain: float = 0.7):
    from high_alt.image_proc.photo.refine import refine_pose
    res["est_ppt_n"], res["est_ppt_e"] = res["est_n"], res["est_e"]
    src, gne = res.get("corr_src_px"), res.get("corr_ground_ne")
    if src is None or len(src) < _REFINE_MIN_BLOCKS:
        res["refined"] = False
        return
    gz = ground_z_fn(gne, (res["est_n"], res["est_e"])) if ground_z_fn is not None else None
    R0 = frame.adapter.R_nc(*frame.att)
    r = refine_pose(src, gne, frame.cam, R0, (res["est_n"], res["est_e"]), frame.h, ground_z=gz, prior_deg=prior_deg)
    dev = float(np.linalg.norm(r["d_angles_deg"][:2])) if r else np.inf
    res["refine_dev_deg"] = dev
    if r:
        res["refine_rms_px"], res["refine_rms_fixed_px"] = r["rms_px"], r["rms_fixed_px"]
    # Accept a tilt correction only if it explains the matched spots clearly better than the readings
    # do (a real tilt error), not marginally (buildings / relief break the flat-ground model either way).
    supported = bool(r and r["ok"] and dev <= max_dev_deg and r["rms_px"] < min_gain * r["rms_fixed_px"])
    res["refined"] = supported
    if supported:
        res["est_n"], res["est_e"] = float(r["ne"][0]), float(r["ne"][1])
        res["refined_h"] = r["h"]
