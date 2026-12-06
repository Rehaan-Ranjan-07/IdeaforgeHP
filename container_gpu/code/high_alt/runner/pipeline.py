"""Search one flattened frame precisely against the map and refine the tilt and position of an answer.

The whole-image search serves the near mode and the precise checks. Coordinates: the reference map has its own local
frame (north, east in metres); prior_ne is the assumed UAV position in that frame, and results are the estimated UAV
position in it.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

from high_alt.image_proc.photo.camera import Camera
from high_alt.image_proc.photo.geometry import ground_to_pixel
from high_alt.image_proc.photo.rectify import Window, footprint_window, rectify

# Agreeing blocks needed for the tilt refinement (half of the 6 x 6 lattice).
_REFINE_MIN_BLOCKS = int(os.environ.get("PPT_REFINE_MIN_BLOCKS", "18"))


@dataclass
class Frame:
    """Hold one frame image with its camera, observed attitude, height above ground and mounting adapter."""
    img: np.ndarray
    cam: Camera
    att: tuple            # observed attitude in the adapter's convention (yaw, pitch, roll) deg
    h: float              # altitude above ground used for rectification (m)
    adapter: object       # geometry.FixedMountAdapter (problem-statement mounting)


class FlatCache:
    """Cache the frame side of every check once per photo (fast flag tmpl_cache).

    At gsd = h / fx the camera ray (hence the source pixel) of each output pixel, the footprint window in pixels, the
    off-nadir mask and the drone pixel are independent of h, so the flattened frame and its turned CFOG copies are shared
    by every check of the photo; only the map side is computed per check.

    Guards (otherwise the normal computation runs): gsd == h / fx (relative 1e-9), no boresight, and the footprint window
    must match the cached pixel size and drone pixel (1e-6 px). Answers equal the uncached code up to float rounding."""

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
        """Return (q, qmask, win, from_cache) for the frame flattened at gsd."""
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
            q.setflags(write=False)              # Shared by every check of the photo
            self.key, self.win, self.q, self.qmask, self.turns = key, win, q, qmask, {}
        return q, qmask, win, False

    def turn_store(self, q):
        """Return the turn dict (rot, scale, features) -> (turned q, mask, CFOG) for q, or None if q is not cached."""
        return self.turns if (q is not None and q is self.q) else None

    def stats(self) -> dict:
        """Return the hit and miss counters of the flattened frame and of the turned copies."""
        return dict(flat_hits=self.hits, flat_misses=self.misses, turn_hits=self.turn_hits, turn_misses=self.turn_misses)


FLAT_CACHE = FlatCache()


def _cache_on() -> bool:
    from high_alt.common import fast as _fast
    return bool(_fast.ON.get("tmpl_cache"))


def flat_frame(frame: Frame, gsd: float, max_off_nadir_deg: float = 60.0, R_bore=None):
    """Return (q, qmask, win) for the frame flattened at gsd, through FLAT_CACHE when tmpl_cache is on."""
    if _cache_on():
        q, qm, win, _ = FLAT_CACHE.flat(frame, gsd, max_off_nadir_deg, R_bore)
        return q, qm, win
    R = frame.adapter.R_nc(*frame.att, R_bore)
    win = footprint_window(frame.cam, R, frame.h, gsd, max_off_nadir_deg)
    q, qmask = rectify(frame.img, frame.cam, R, frame.h, win, max_off_nadir_deg)
    qmask &= (q > 0) if q.ndim == 2 else (q.max(-1) > 0)
    return q, qmask, win


def turned_features(q, qmask, uav_px, rot, sc, feat, n_orient=9, sigma_grad=1.0, sigma_space=2.5):
    """Return (turned q, turned mask, CFOG) of the flattened frame, cached per (turn, scale, features) when possible."""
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
    """Return the map-frame window that covers the footprint around the prior plus the search margin."""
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
    """Search the map window with the flattened frame (whole-image CFOG search) and return the best position.

    Returns dict(est_n, est_e, dense_score, dense_ratio, success, ...).
    crop_later=True (with crop_test off) keeps the crop-test inputs in out["_crop_args"] for crop_from_state.
    try_search: "grid" (every turn x scale try) or "c2f" (coarse-to-fine walk, dense._c2f_order)."""
    from high_alt.runner.matching.dense import crop_consistency, match_dense
    search_gsd = dense_kw.pop("search_gsd", None)
    if search_gsd and gsd < 0.9 * float(search_gsd) and ref_cache is None:
        # Two-resolution search: at low altitude the photo's pixel is small and a fixed margin in metres costs many
        # pixels. 1) All turn tries and the crop test at search_gsd over the whole window; 2) only the winning turn, at
        # the photo's own resolution, in a small window around that answer.
        common = dict(max_off_nadir_deg=max_off_nadir_deg, R_bore=R_bore, ground_z_fn=ground_z_fn,
                      refine_prior_deg=refine_prior_deg, refine_max_dev_deg=refine_max_dev_deg, refine_min_h=refine_min_h,
                      deadline=deadline)
        c = localize_dense(frame, ref_sampler, prior_ne, float(search_gsd), search_m=search_m, rotations=rotations,
                           scales=scales, crop_test=crop_test, refine=False, crop_later=crop_later,
                           try_search=try_search, **common, **dense_kw)
        if not c.get("success"):
            return c
        # Doubtful coarse answer (crop spread > 3 gsd): fall back to the full-resolution search (~2% of development answers).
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
    q, qmask, win = flat_frame(frame, gsd, max_off_nadir_deg, R_bore)
    out = dict(method="ppt", matcher="dense", success=False)
    # Map-side features and FFTs are computed once and shared by the search, the crop test and the block matches.
    dense_kw = dict(dense_kw)
    if np.any(ref_valid) and "Rdesc" not in dense_kw:
        from high_alt.runner.matching.dense import RefFFT, cfog
        f = dense_kw.get("feat") or cfog
        dense_kw["Rdesc"] = f(ref_img, ref_valid, dense_kw.get("n_orient", 9),
                              float(np.hypot(dense_kw.get("sigma_grad", 1.0), dense_kw.get("ref_blur", 0.0))),
                              dense_kw.get("sigma_space", 2.5))
        dense_kw["ref_fft"] = RefFFT(dense_kw["Rdesc"], ref_valid)
    turned = None
    if _cache_on() and FLAT_CACHE.turn_store(q) is not None:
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
    if len(m.get("tries", ())) > 1:  # Per try: (rot, scale, score, dn, de in m from the answer)
        t = np.array(m["tries"], float)
        dne = ref_win.px_to_ne(t[:, 3:5]) - est[None]
        out["dense_tries"] = [(float(a), float(b), round(float(c), 4), round(float(n), 1), round(float(e), 1))
                              for (a, b, c), (n, e) in zip(t[:, :3], dne)]
    if crop_test is not False and crop_test is not None and not (
            not isinstance(crop_test, bool) and m["score"] < float(crop_test)):
        # Crop test: the spread (m) of the positions of 4 overlapping parts of the frame. A numeric crop_test is a
        # score threshold; the costly test runs only for answers that pass it.
        if late():
            out.update(crop_max_m=np.inf, crop_med_m=np.inf, out_of_time=True)
        else:
            mx, md = crop_consistency(q, qmask, ref_img, ref_valid, win.origin_px, m, **dense_kw)
            out.update(crop_max_m=mx * gsd, crop_med_m=md * gsd)
    elif crop_later:
        out["_crop_args"] = (q, qmask, ref_img, ref_valid, win.origin_px, m, dense_kw, gsd)
    # Precise-match position before the tilt refinement, used by the tile re-anchor.
    out["est0_n"], out["est0_e"] = out["est_n"], out["est_e"]
    # Inputs of the refinement and the crop test, so that finish_from_state can run them later without recomputing.
    state = dict(frame=frame, q=q, qmask=qmask, ref_img=ref_img, ref_valid=ref_valid, win=win, ref_win=ref_win, R=R,
                 m=m, dense_kw=dense_kw, gsd=gsd)
    if keep_state:
        out["_state"] = state
    # refine_min_h: a 0.5 deg tilt error moves the answer by h * 0.0087 (< 3 m below 300 m, against sigma >= 8 m),
    # and the 36 block searches cost ~45% of the time.
    if refine and not defer_refine and frame.h >= refine_min_h and not late():
        _refine_from_state(out, state, ground_z_fn, refine_prior_deg, refine_max_dev_deg)
    return out


def _refine_from_state(out, st, ground_z_fn, refine_prior_deg, refine_max_dev_deg):
    """Refine the tilt and position of the answer in `out` from its saved state."""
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
    """Run the crop test and/or the tilt refinement of a keep_state=True answer, reusing its window and features.

    Returns a copy of `out`."""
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
    """Run the deferred crop test of a crop_later=True answer; update `out` in place and return it."""
    from high_alt.runner.matching.dense import crop_consistency
    args = out.pop("_crop_args", None)
    if args is not None:
        q, qmask, ref_img, ref_valid, origin, m, kw, gsd = args
        mx, md = crop_consistency(q, qmask, ref_img, ref_valid, origin, m, **kw)
        out.update(crop_max_m=mx * gsd, crop_med_m=md * gsd)
    return out


def _refine_answer(res, frame, ground_z_fn, prior_deg, max_dev_deg, min_gain: float = 0.7):
    """Fit the pose to the block correspondences and accept it only if it clearly beats the observed attitude."""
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
    # Accept a tilt correction only if it fits the matched points clearly better than the attitude readings (relief
    # breaks the flat-ground model either way).
    supported = bool(r and r["ok"] and dev <= max_dev_deg and r["rms_px"] < min_gain * r["rms_fixed_px"])
    res["refined"] = supported
    if supported:
        res["est_n"], res["est_e"] = float(r["ne"][0]), float(r["ne"][1])
        res["refined_h"] = r["h"]
