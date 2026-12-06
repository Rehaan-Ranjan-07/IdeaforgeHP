"""Localise one frame against a reference map with one of the compared methods.

Methods (what metadata each one uses):
  raw    : undistorted frame, no rotation/scale/tilt correction. UAV assumed at the image centre.
           Also reports 'raw+nadirpx': same match, but the UAV pixel is found from the attitude
           after matching (tilt used only for the answer, not for the image).
  nadir  : brief's baseline B0. Warp north-up at metric scale using heading + altitude, but
           assume the camera points straight down (ignores pitch/roll).
  ppt    : brief's B1. Full warp using heading, pitch, roll, altitude (+ optional boresight).

All methods search the same map area, so differences come from the image and the UAV pixel.
Coordinates: the reference map has its own local frame (N, E metres); prior_ne is where we
think the UAV is in that frame. Results report the estimated UAV position in that frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import time

import numpy as np

from .camera import Camera, pinhole_like
from .geometry import ground_to_pixel, nadir_pixel
from .match import apply_h, fit_model, mask_grid, match, residual_metrics
from .rectify import Window, footprint_window, rectify, undistort  # noqa: F401


@dataclass
class Frame:
    img: np.ndarray
    cam: Camera
    att: tuple            # observed attitude in the adapter's convention (yaw, pitch, roll) deg
    h: float              # altitude above ground used for rectification (m)
    adapter: type         # geometry.PSAdapter or geometry.DJIGimbalAdapter


def reference_window(frame: Frame, prior_ne, gsd, search_m, max_off_nadir_deg, R_bore=None) -> Window:
    """Map-frame window covering the (observed-attitude) footprint around the prior, plus margin."""
    R = frame.adapter.R_nc(*frame.att, R_bore)
    w = footprint_window(frame.cam, R, frame.h, gsd, max_off_nadir_deg, margin_m=search_m, include_uav=True)
    return w.shifted(-prior_ne[0], -prior_ne[1])


def localize(frame: Frame, ref_sampler, prior_ne, method: str, gsd: float, R_bore=None,
             search_m: float = 30.0, max_off_nadir_deg: float = 60.0, ratio: float = 0.8,
             min_inliers: int = 12, ransac_px: float = 3.0, keep_corr: bool = False,
             ref_cache: dict | None = None, model: str = "homography", clahe: bool = False, matcher: str = "sift",
             polarity: str = "normal", matcher_opts: dict | None = None) -> dict:
    """model: geometric model fitted to the matches. 'similarity' / 'translation' only make sense
    for the warped methods (nadir, ppt), where photo and map already share orientation and scale;
    the raw method always uses a full homography."""
    cam, adapter = frame.cam, frame.adapter
    if ref_cache is not None and "win" in ref_cache:
        ref_win, ref_img, ref_valid = ref_cache["win"], ref_cache["img"], ref_cache["valid"]
    else:
        ref_win = reference_window(frame, prior_ne, gsd, search_m, max_off_nadir_deg, R_bore)
        ref_img, ref_valid = ref_sampler(ref_win)
        if ref_cache is not None:
            ref_cache.update(win=ref_win, img=ref_img, valid=ref_valid)

    out = dict(method=method, model="homography" if method == "raw" else model)
    R_obs = adapter.R_nc(*frame.att, R_bore)
    if method == "raw":
        qcam = cam if cam.is_ideal else pinhole_like(cam, max_off_nadir_deg)
        if cam.is_ideal:
            q, qmask = frame.img, frame.img > 0 if frame.img.ndim == 2 else frame.img.max(-1) > 0
        else:
            q, qmask = undistort(frame.img, cam, qcam)
        uav_q = np.array([qcam.cx, qcam.cy])
        nad_q, _ = nadir_pixel(qcam, R_obs)
        q_to_src = None
    elif method in ("nadir", "ppt"):
        att = frame.att if method == "ppt" else adapter.nadir_attitude(*frame.att)
        R = adapter.R_nc(*att, R_bore if method == "ppt" else None)
        win = footprint_window(cam, R, frame.h, gsd, max_off_nadir_deg)
        q, qmask = rectify(frame.img, cam, R, frame.h, win, max_off_nadir_deg)
        qmask &= (q > 0) if q.ndim == 2 else (q.max(-1) > 0)  # ignore empty (zero) source pixels
        uav_q = win.origin_px
        nad_q = None

        def q_to_src(px, win=win, R=R):
            uv, _ = ground_to_pixel(win.px_to_ne(px), cam, R, frame.h)
            return uv
    else:
        raise ValueError(method)

    best = None
    for inv in {"normal": [False], "inverted": [True], "both": [False, True]}[polarity]:
        a, b = match(q, ref_img, qmask, ref_valid, matcher=matcher, ratio=ratio, clahe=clahe, invert1=inv,
                     **(matcher_opts or {}))
        Hc, ic = fit_model(a, b, "homography" if method == "raw" else model, ransac_px)
        if best is None or ic.sum() > best[3].sum():
            best = (a, b, Hc, ic, inv)
    p1, p2, H, inl, used_inv = best
    out["inverted"] = bool(used_inv)
    n_inl = int(inl.sum())
    out.update(n_matches=len(p1), n_inliers=n_inl, inlier_ratio=n_inl / max(len(p1), 1),
               success=bool(H is not None and n_inl >= min_inliers))
    if H is None:
        return out
    est = ref_win.px_to_ne(apply_h(H, uav_q))[0]
    out.update(est_n=est[0], est_e=est[1])
    if nad_q is not None:
        est2 = ref_win.px_to_ne(apply_h(H, nad_q))[0]
        out.update(est_nadirpx_n=est2[0], est_nadirpx_e=est2[1])
    m = residual_metrics(H, mask_grid(qmask))
    out.update(scale=m["scale"], rot_deg=m["rot_deg"],
               persp_max_m=m["persp_max_px"] * gsd, persp_med_m=m["persp_med_px"] * gsd)
    if keep_corr and q_to_src is not None:
        out["corr_src_px"] = q_to_src(p1[inl])
        out["corr_ground_ne"] = ref_win.px_to_ne(p2[inl])
    out["_H"] = H
    out["_q"], out["_qmask"] = q, qmask
    out["_ref"] = ref_img
    out["_uav_q"] = uav_q
    return out


def localize_dense(frame: Frame, ref_sampler, prior_ne, gsd: float, search_m: float = 30.0,
                   max_off_nadir_deg: float = 60.0, ref_cache: dict | None = None, rotations=(0.0,),
                   scales=(1.0,), R_bore=None, crop_test: bool = False, refine: bool = False,
                   ground_z_fn=None, refine_prior_deg: float = 3.0, refine_max_dev_deg: float = 4.0,
                   crop_later: bool = False, try_search: str = "grid", refine_min_h: float = 0.0,
                   deadline: float | None = None, **dense_kw) -> dict:
    """Whole-picture search (ppt.dense, CFOG edge directions): slide the flattened frame over the map
    window and take the best-scoring position. Works where point matchers find too few shared spots
    (plain scrub, heat vs daylight). Returns dict(est_n, est_e, dense_score, dense_ratio, success).
    crop_later=True (with crop_test off): keep what the crop test needs in out["_crop_args"] so the caller can run
    it later only if this answer matters (crop_from_state). try_search: "grid" (every turn x scale try) or "c2f"
    (coarse-to-fine walk over the same tries, ppt.dense._c2f_order)."""
    from .dense import crop_consistency, match_dense
    search_gsd = dense_kw.pop("search_gsd", None)
    search_px = dense_kw.pop("search_px", None)
    if search_gsd and search_px:
        # size rule (option): turn search at the ground pixel that makes the flattened photo ~search_px wide (never
        # finer than search_gsd) - covers every altitude, not only < ~200 m (the photo is ~400 px at any height)
        R0 = frame.adapter.R_nc(*frame.att, R_bore)
        w0 = footprint_window(frame.cam, R0, frame.h, gsd, max_off_nadir_deg)
        search_gsd = max(float(search_gsd), max(w0.width, w0.height) * gsd / float(search_px))
    if search_gsd and gsd < 0.9 * float(search_gsd) and ref_cache is None:
        # TWO-RESOLUTION search (speed, 2026-11-09 night): at low altitude the photo's ground pixel is fine (0.5 m at
        # 100 m) and the fixed metre search margin costs many pixels (late frames on the Jetson-like run were the low
        # ones). 1) every turn try + the crop test at search_gsd over the whole window (crop limits are metres);
        # 2) the winning turn only, at the photo's own resolution, in a small window around that answer -> precise
        # position and the score the safety gate uses.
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
        # as without the speed-up (a crop-only recheck at the coarse turn let 2 wrong-area look-alikes through that the
        # full search refuses); ~2% of dev answers take this path.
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
    win = footprint_window(frame.cam, R, frame.h, gsd, max_off_nadir_deg)
    q, qmask = rectify(frame.img, frame.cam, R, frame.h, win, max_off_nadir_deg)
    qmask &= (q > 0) if q.ndim == 2 else (q.max(-1) > 0)
    out = dict(method="ppt", matcher="dense", success=False)
    # map-side features + FFTs ONCE per photo, shared by the search, the crop test and the block matches (they each
    # recomputed them before: ~6% of the time; same numbers)
    dense_kw = dict(dense_kw)
    if np.any(ref_valid) and "Rdesc" not in dense_kw:
        from .dense import RefFFT, cfog
        f = dense_kw.get("feat") or cfog
        dense_kw["Rdesc"] = f(ref_img, ref_valid, dense_kw.get("n_orient", 9),
                              float(np.hypot(dense_kw.get("sigma_grad", 1.0), dense_kw.get("ref_blur", 0.0))),
                              dense_kw.get("sigma_space", 2.5))
        dense_kw["ref_fft"] = RefFFT(dense_kw["Rdesc"], ref_valid)
    m = match_dense(q, qmask, ref_img, ref_valid, win.origin_px, rotations, scales, search=try_search,
                    deadline=deadline, **dense_kw)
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
        if late():                 # no time left to verify -> treat as unsure (the safety gate refuses it)
            out.update(crop_max_m=np.inf, crop_med_m=np.inf, out_of_time=True)
        else:
            mx, md = crop_consistency(q, qmask, ref_img, ref_valid, win.origin_px, m, **dense_kw)
            out.update(crop_max_m=mx * gsd, crop_med_m=md * gsd)
    elif crop_later:
        out["_crop_args"] = (q, qmask, ref_img, ref_valid, win.origin_px, m, dense_kw, gsd)
    # refine_min_h: skip the tilt refinement below this height - a 0.5 deg tilt error moves the answer by
    # h * 0.0087 (< 3 m below 300 m vs sigma >= 8 m) and the 36 block searches were ~45% of the time
    if refine and frame.h >= refine_min_h and not late():  # tilt + position from block matches (out of time: skip)
        from .dense import block_matches
        fp, rp = block_matches(q, qmask, ref_img, ref_valid, win.origin_px, m, local_px=16, **dense_kw)
        out["n_blocks"] = int(len(fp))
        if len(fp) >= 15:
            uv, _ = ground_to_pixel(win.px_to_ne(fp), frame.cam, R, frame.h)
            out["corr_src_px"], out["corr_ground_ne"] = uv, ref_win.px_to_ne(rp)
            _refine_answer(out, frame, ground_z_fn, refine_prior_deg, refine_max_dev_deg)
    return out


def crop_from_state(out: dict) -> dict:
    """Run the deferred crop test of a localize_dense(..., crop_later=True) answer (updates and returns out)."""
    from .dense import crop_consistency
    args = out.pop("_crop_args", None)
    if args is not None:
        q, qmask, ref_img, ref_valid, origin, m, kw, gsd = args
        mx, md = crop_consistency(q, qmask, ref_img, ref_valid, origin, m, **kw)
        out.update(crop_max_m=mx * gsd, crop_med_m=md * gsd)
    return out


# ----------------------------------------------------------------------------- recommended setup
DEFAULT_STAGES = (
    dict(matcher="loftr", clahe=True, polarity="both"),          # fast, strong on thermal
    dict(matcher="matchanything", clahe=True, polarity="both"),  # fallback: rescued ~half of LoFTR's failures
)


def accept(res: dict, min_inliers: int = 12, max_scale_dev: float = 0.15, max_rot_deg: float = 6.0) -> bool:
    """Answer only if enough matched spots AND the fit looks like a pure shift (as it must after PPT)."""
    return (res.get("n_inliers", 0) >= min_inliers and "est_n" in res
            and abs(res.get("scale", np.nan) - 1) < max_scale_dev and abs(res.get("rot_deg", np.nan)) < max_rot_deg)


def localize_cascade(frame: Frame, ref_sampler, prior_ne, gsd: float, stages=DEFAULT_STAGES,
                     refine: bool = True, ground_z_fn=None, refine_prior_deg: float = 3.0,
                     refine_max_dev_deg: float = 4.0, alt_correct: bool = True,
                     alt_sweep=(0.75, 1.33), dense=False, dense_min_ratio: float = 1.0, dense_min_score: float = 0.0,
                     dense_tight_m: float = 0.0, dense_kw: dict | None = None, dense_sure_score: float = 0.15,
                     dense_crop_max_m: float = 20.0, dense_gate: str = "and", dense_crop_sigma: float = 0.0,
                     dense_refine: bool = False, time_budget_s: float | None = None, **kw) -> dict:
    """dense=True: when every point-matching stage fails, fall back to the whole-picture search
    (localize_dense); dense="always": also run it first for every frame and record it (dense_est_n/e);
    time_budget_s: stop starting slow fallback stages after this many seconds (answer "no match" instead).
    dense="first" (recommended): whole-picture search first, answered directly when its peak is decent
    (dense_score >= dense_min_score, use 0.08) AND the 4-part crop test agrees (spread <= dense_crop_max_m),
    else the point stages decide (no match if they fail too). dense_gate="or": strong peak OR crop agreement. dense_tight_m > 0: first retry the first point stage on a tight window
    (+- dense_tight_m) around the dense position; else answer with the dense position if its peak is
    clear enough (dense_ratio >= dense_min_ratio)."""
    import time as _time
    if time_budget_s is not None:  # Jetson: never let the slow point-matcher fallback overrun the budget
        kw["deadline"] = _time.perf_counter() + time_budget_s
    sm, mo = kw.get("search_m", 30.0), kw.get("max_off_nadir_deg", 60.0)
    d = None
    if dense == "first":
        # Whole-picture search first (with a few small turns); answer at once if the peak is strong or the
        # crop test agrees, else ask the point matchers; if they also fail -> no match.
        d = localize_dense(frame, ref_sampler, prior_ne, gsd, search_m=sm, max_off_nadir_deg=mo, crop_test=True,
                           refine=dense_refine, ground_z_fn=ground_z_fn, deadline=kw.get("deadline"),
                           **(dense_kw or {}))
        if d["success"]:
            d["dense_est_n"], d["dense_est_e"] = d["est_n"], d["est_e"]
            crop_lim = dense_crop_max_m
            if dense_crop_sigma > 0:  # scale the crop limit with the PS tolerance (sigma grows with height)
                from .scoring import ps_sigma
                crop_lim = max(crop_lim, dense_crop_sigma * float(ps_sigma(frame.h, frame.cam.fx)))
            crop_ok = d.get("crop_max_m", np.inf) <= crop_lim
            if dense_gate == "and":  # default: a decent peak AND the 4 parts agree (safe when the area is wrong)
                sure = d["dense_score"] >= dense_min_score and crop_ok
            else:                    # "or" (older, answers more, but ~6-8% false answers in a wrong area)
                sure = (d["dense_score"] >= dense_sure_score or crop_ok) and d["dense_score"] >= dense_min_score
            if sure:
                d["stage"] = "dense"
                return d
        if not stages:  # no point-matcher fallback (fast mode): unsure -> no match
            d["success"], d["stage"] = False, "dense_unsure"
            return d
        res = _cascade_points(frame, ref_sampler, prior_ne, gsd, stages, refine, ground_z_fn, refine_prior_deg,
                              refine_max_dev_deg, alt_correct, alt_sweep, **kw)
        if res.get("success"):
            res["points_success"] = True
            res["pts_est_n"], res["pts_est_e"] = res["est_n"], res["est_e"]
        for k in ("dense_est_n", "dense_est_e", "dense_score", "dense_ratio", "crop_max_m"):
            if k in d:
                res[k] = d[k]
        return res
    if dense == "always":  # run the whole-picture search for every frame and record it (for decision rules)
        d = localize_dense(frame, ref_sampler, prior_ne, gsd, search_m=sm, max_off_nadir_deg=mo, **(dense_kw or {}))
    res = _cascade_points(frame, ref_sampler, prior_ne, gsd, stages, refine, ground_z_fn, refine_prior_deg,
                          refine_max_dev_deg, alt_correct, alt_sweep, **kw)
    if res.get("success"):
        res["points_success"] = True
        res["pts_est_n"], res["pts_est_e"] = res["est_n"], res["est_e"]
        if d is not None and d["success"]:
            res.update(dense_est_n=d["est_n"], dense_est_e=d["est_e"], dense_score=d["dense_score"],
                       dense_ratio=d["dense_ratio"])
        return res
    if not dense:
        return res
    if d is None:
        d = localize_dense(frame, ref_sampler, prior_ne, gsd, search_m=sm, max_off_nadir_deg=mo, **(dense_kw or {}))
    if not d["success"]:
        return res
    d["dense_est_n"], d["dense_est_e"] = d["est_n"], d["est_e"]
    if dense_tight_m > 0:
        kw2 = dict(kw, search_m=dense_tight_m)
        t = localize(frame, ref_sampler, (d["est_n"], d["est_e"]), "ppt", gsd, keep_corr=refine, **stages[0], **kw2)
        if accept(t) and np.hypot(t["est_n"] - d["est_n"], t["est_e"] - d["est_e"]) <= dense_tight_m:
            t.update(success=True, stage="dense+points", dense_score=d["dense_score"], dense_ratio=d["dense_ratio"],
                     dense_est_n=d["est_n"], dense_est_e=d["est_e"])
            if refine:
                _refine_answer(t, frame, ground_z_fn, refine_prior_deg, refine_max_dev_deg)
            return t
    d["stage"] = "dense"
    d["n_inliers_points"] = res.get("n_inliers", 0)
    d["success"] = bool(d["dense_ratio"] >= dense_min_ratio and d["dense_score"] >= dense_min_score)
    return d


def _cascade_points(frame: Frame, ref_sampler, prior_ne, gsd: float, stages=DEFAULT_STAGES,
                    refine: bool = True, ground_z_fn=None, refine_prior_deg: float = 3.0,
                    refine_max_dev_deg: float = 4.0, alt_correct: bool = True,
                    alt_sweep=(0.75, 1.33), deadline=None, **kw) -> dict:
    """Try each matching stage in turn and stop at the first accepted answer. deadline (time.perf_counter()
    value): stop starting new (slow) stages once it has passed -> "no match" instead of overrunning the budget.
    Returns the accepted result (with 'stage' set), or the last result with success=False ('no match').

    refine=True: after an accepted match, work out the camera position + a small tilt correction from
    all matched spots (readings used as a soft guess, ppt.refine.refine_pose). ground_z_fn(ne, est_ne)
    may give ground heights of map points relative to the ground at the estimated drone position
    (e.g. from a DEM); default flat.
    alt_correct=True: if a match is right except for its size, re-flatten with height x scale.
    The refined position is used only if the solved tilt stays within refine_max_dev_deg of the readings;
    the plain answer is kept in est_ppt_n / est_ppt_e."""
    cache, res = {}, {}
    import time as _time
    late = lambda: deadline is not None and _time.perf_counter() > deadline  # noqa: E731
    for k, st in enumerate(stages):
        if late():
            break
        res = localize(frame, ref_sampler, prior_ne, "ppt", gsd, ref_cache=cache, keep_corr=refine, **st, **kw)
        res["stage"] = k
        if not accept(res) and alt_correct and _height_off(res):
            # Size is off but the rest looks right: the drone's height above THIS ground differs from the
            # reading (hills / take-off elevation). True height ~ reading x fitted scale -> flatten again.
            h2 = frame.h * float(res["scale"])
            f2 = Frame(frame.img, frame.cam, frame.att, h2, frame.adapter)
            # same pixel size as the cached map window: only the height (hence the flattening) changes
            res2 = localize(f2, ref_sampler, prior_ne, "ppt", gsd, ref_cache=cache,
                            keep_corr=refine, **st, **kw)
            res2["stage"], res2["h_corrected"] = k, h2
            if accept(res2):
                res, frame = res2, f2
        if accept(res):
            res["success"] = True
            if refine:
                _refine_answer(res, frame, ground_z_fn, refine_prior_deg, refine_max_dev_deg)
            return res
    # Nothing matched: the height above this ground may be far from the reading (hills, take-off
    # elevation). Try a few height guesses with the first stage; keep only a sane result.
    for f in (alt_sweep if alt_correct else ()):
        if late():
            break
        h2 = frame.h * f
        f2 = Frame(frame.img, frame.cam, frame.att, h2, frame.adapter)
        r2 = localize(f2, ref_sampler, prior_ne, "ppt", gsd, ref_cache=cache, keep_corr=refine, **stages[0], **kw)
        r2["stage"], r2["h_corrected"] = 0, h2
        if not accept(r2) and _height_off(r2):  # refine the guess with the fitted size
            h3 = h2 * float(r2["scale"])
            f3 = Frame(frame.img, frame.cam, frame.att, h3, frame.adapter)
            r3 = localize(f3, ref_sampler, prior_ne, "ppt", gsd, ref_cache=cache, keep_corr=refine, **stages[0], **kw)
            r3["stage"], r3["h_corrected"] = 0, h3
            if accept(r3):
                r2, f2 = r3, f3
        if accept(r2):
            r2["success"] = True
            if refine:
                _refine_answer(r2, f2, ground_z_fn, refine_prior_deg, refine_max_dev_deg)
            return r2
    res["success"] = False
    return res


def _height_off(res, min_inliers: int = 12, max_rot_deg: float = 6.0) -> bool:
    """Enough spots and no turning, but the size differs by more than 15% (within 0.5x-2x)."""
    sc = res.get("scale", np.nan)
    return (res.get("n_inliers", 0) >= min_inliers and abs(res.get("rot_deg", np.nan)) < max_rot_deg
            and 0.5 < sc < 2.0 and abs(sc - 1) >= 0.15)


def _refine_answer(res, frame, ground_z_fn, prior_deg, max_dev_deg, min_gain: float = 0.7):
    from .refine import refine_pose
    res["est_ppt_n"], res["est_ppt_e"] = res["est_n"], res["est_e"]
    src, gne = res.get("corr_src_px"), res.get("corr_ground_ne")
    if src is None or len(src) < 15:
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
