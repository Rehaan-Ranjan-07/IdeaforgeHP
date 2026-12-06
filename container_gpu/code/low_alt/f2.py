"""F'' components on D's side: settings, reach NMS, X4 pose with the BIC test (2.0.0), a-contrario confidence (2.2.0), E0.

D is this package's retrieval, CFOG and X3 path; B is the second back-end (b_client.py); E0 combines their answers.
Port of the source package's code (eval/x4_pose.py + final/x4_bic.py, x3_rerank.py's early stop, q04_vote_cfog.py's
GEOLOC_NMS_REACH; 2.2.0: x3_rerank.py's GEOLOC_X3_CONF places and f2_combine.py's confidence column, final/confidence.py
vendored as low_alt/confidence.py). The numbers are the source's, unchanged. Settings come from f2.json; GEOLOC_LOW_MODE=legacy|f2 overrides
its mode, and legacy turns every F'' part off (the 1.x pipeline, constants.json and rule/ as they were).

scipy is imported inside functions (see low_alt/__init__.py).
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def settings():
    """Return f2.json with the environment overrides applied; legacy mode turns every F'' part off."""
    s = json.load(open(os.path.join(HERE, "f2.json")))
    mode = os.environ.get("GEOLOC_LOW_MODE", s["mode"]).strip().lower()
    if mode not in ("f2", "legacy"):
        raise ValueError(f"GEOLOC_LOW_MODE={mode!r}: expected f2 or legacy")
    s["mode"] = mode
    if mode == "legacy":
        s.update(nms_reach={"on": False, "max_alt_m": 0.0}, x3_early_stop_inliers=0, answer="frozen_rule",
                 x4={"on": False}, samf="paper", prep=None, b={"on": False}, confidence={"on": False},
                 x3_conf={"on": False, "reserve_s": 0.0})
    else:
        if "GEOLOC_LOW_B" in os.environ:
            s["b"] = dict(s["b"], on=os.environ["GEOLOC_LOW_B"] == "1")
        if "GEOLOC_LOW_CONF" in os.environ:
            s["confidence"] = dict(s["confidence"], on=os.environ["GEOLOC_LOW_CONF"] == "1")
        if "GEOLOC_X3_CONF" in os.environ:
            s["x3_conf"] = dict(s["x3_conf"], on=os.environ["GEOLOC_X3_CONF"] == "1")
    if not s["confidence"]["on"]:                 # 2.2.1: confidence-only X3 matches are useful only for the confidence.
        s["x3_conf"] = dict(s["x3_conf"], on=False)
    if "GEOLOC_B_START" in os.environ and s.get("b"):
        if os.environ["GEOLOC_B_START"] not in ("lazy", "eager"):
            raise ValueError(f"GEOLOC_B_START={os.environ['GEOLOC_B_START']!r}: expected lazy or eager")
        s["b"] = dict(s["b"], start=os.environ["GEOLOC_B_START"])
    if "GEOLOC_B_OVERLAP" in os.environ and s.get("b"):
        s["b"] = dict(s["b"], overlap=os.environ["GEOLOC_B_OVERLAP"] == "1")
    return s


def nms_reach(xy, radius, k):
    """Greedy NMS in score order (xy sorted best first) with a Chebyshev box: a tile is suppressed only if its centre lies
    inside an already kept tile's CFOG reach (|dE|, |dN| <= radius = cfog_margin x tile side). Source: q04_vote_cfog.search
    with GEOLOC_NMS_REACH=1."""
    alive = np.ones(len(xy), bool)
    keep = []
    for j in range(len(xy)):
        if not alive[j]:
            continue
        keep.append(j)
        if len(keep) == k:
            break
        alive &= np.maximum(np.abs(xy[:, 0] - xy[j, 0]), np.abs(xy[:, 1] - xy[j, 1])) > radius
    return np.array(keep, int)


# ------------------------------------------------------------------------------------------------------------- X4
def _rotvec(w):
    """Return the rotation matrix of rotation vector w (Rodrigues' formula)."""
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(w) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def to_world(px, py, ce, cn, g, w, h):
    """Convert a pixel of a north-up w x h crop at g m/px centred on (ce, cn) to map (E, N) (x3_rerank.to_world)."""
    return ce + (px - (w - 1) / 2) * g, cn + ((h - 1) / 2 - py) * g


def x4_solve(G_rep, M, h0, pos0, g, prior_deg, prior_h_frac, f_scale_px, min_points):
    """Fit attitude error (3 angles), position and height, with the reported attitude as a soft prior (x4_pose.solve).

    G_rep (n, 2): ground E, N of each matched query pixel relative to the camera's nadir under the reported attitude;
    M (n, 2): its matched map E, N; pos0: start position (E, N); g: m/px. Returns a dict, or None with fewer than
    min_points matches."""
    from scipy.optimize import least_squares
    n = len(M)
    if n < min_points:
        return None
    d_rep = np.column_stack([G_rep, np.full(n, -h0)])
    scale = math.sqrt(n)

    def ground(w, e, nn, h):
        d = d_rep @ _rotvec(w).T
        t = h / np.maximum(-d[:, 2], 1e-6)
        return np.column_stack([e + t * d[:, 0], nn + t * d[:, 1]])

    def res(x):
        r = (ground(x[:3], x[3], x[4], x[5]) - M).ravel() / g
        prior = np.r_[np.degrees(x[:3]) / prior_deg, (x[5] - h0) / (prior_h_frac * h0)] * f_scale_px * scale
        return np.r_[r, prior]

    def med_rms(f):
        r = f[: 2 * n].reshape(-1, 2)
        return float(np.sqrt(np.median((r ** 2).sum(1))))

    fix = least_squares(lambda y: res(np.r_[0.0, 0.0, 0.0, y]), np.r_[pos0[0], pos0[1], h0], loss="soft_l1", f_scale=f_scale_px,
                        x_scale=np.r_[5.0, 5.0, 5.0])
    sol = least_squares(res, np.r_[0.0, 0.0, 0.0, fix.x], loss="soft_l1", f_scale=f_scale_px,
                        x_scale=np.r_[[math.radians(0.5)] * 3, 5.0, 5.0, 5.0])
    w = np.degrees(sol.x[:3])
    return dict(e=float(sol.x[3]), n=float(sol.x[4]), h=float(sol.x[5]), w_deg=w.tolist(), dev_deg=float(math.hypot(w[0], w[1])),
                rms_px=med_rms(sol.fun), rms_fixed_px=med_rms(fix.fun), n_pts=n, success=bool(sol.success))


def x4_bic(pq, ps, g, q_w, q_h, crop, axis_offset, alt, x3_en, cfg):
    """Keep the free-attitude fit only if the solver converged and the fit lowers BIC (x4_bic.py):
    n2 ln(rms_fixed^2 / rms_free^2) > 3 ln(n2), with 3 extra angles and n2 = 2 x points.
    Returns (e, n, info): the X4 position when accepted, otherwise X3's."""
    ce, cn, sw, sh = crop
    oe, on = axis_offset
    G_rep = np.column_stack(to_world(pq[:, 0], pq[:, 1], oe, on, g, q_w, q_h))
    M = np.column_stack(to_world(ps[:, 0], ps[:, 1], ce, cn, g, sw, sh))
    r = x4_solve(G_rep, M, float(alt), x3_en, g, cfg["prior_deg"], cfg["prior_h_frac"], cfg["f_scale_px"], cfg["min_points"])
    info = dict(x4_accepted=0, x4_n_pts=int(len(pq)))
    if r is None:
        return x3_en[0], x3_en[1], info
    info.update(x4_dev_deg=r["dev_deg"], x4_rms_px=r["rms_px"], x4_rms_fixed_px=r["rms_fixed_px"], x4_success=r["success"])
    n2 = 2 * r["n_pts"]
    acc = (r["success"] and r["rms_fixed_px"] > 0 and r["rms_px"] > 0
           and n2 * math.log((r["rms_fixed_px"] / r["rms_px"]) ** 2) > 3 * math.log(n2))
    if not acc:
        return x3_en[0], x3_en[1], info
    info["x4_accepted"] = 1
    return r["e"], r["n"], info


# ----------------------------------------------------------------------------------------------------- confidence
def x3_conf_places(cand_log, alt, cam_fx):
    """Return the evidence of every valid X3 fit against this frame's own null (x3_rerank.py's x3_conf_places,
    GEOLOC_X3_CONF, 6 Dec package).

    cand_log: one dict per matched candidate in match order, rank / inl / matches / valid / e / n (e, n rounded to 0.01 m as the
    source logs them) and confonly=True for the confidence-only matches after an early stop. Returns [[e, n, log10 NFA]], answer
    fits first, then the confidence-only fits (the source's order)."""
    from . import confidence as CONF
    conf_inl = [(e_["rank"], e_["inl"]) for e_ in cand_log]
    same = 2.0 * math.hypot(8.0, 3.0 * max(float(alt), 100.0) / float(cam_fx))   # E0 radius (2 sigma): one place.
    fits = [e_ for e_ in cand_log if e_["valid"] and e_.get("e") is not None]

    def place(e_):
        null = [n_ for k_, n_ in conf_inl if not any(f_["rank"] == k_ and math.hypot(f_["e"] - e_["e"], f_["n"] - e_["n"]) <= same for f_ in fits)]
        lv = CONF.log10_nfa_d_frame(e_["inl"], null, len(conf_inl))
        if lv is None:
            lv = CONF.log10_nfa_d(e_["matches"], e_["inl"], len(conf_inl))
        return [e_["e"], e_["n"], round(lv, 3)]
    return [place(e_) for e_ in fits if not e_.get("confonly")] + [place(e_) for e_ in fits if e_.get("confonly")]


def answer_confidence(answer_en, places, b, sigma):
    """Return the a-contrario posterior of the answer's place over D's verified places and B's checked place
    (f2_combine.py's confidence column). B's place counts whenever B checked one, even when its block test refused it.
    Places within 2 sigma are one place."""
    from . import confidence as CONF
    pl = [tuple(p) for p in (places or [])]
    if b is not None and b.get("est_e") is not None and b.get("sig_blocks") is not None and b.get("thr") is not None:
        be, bn = float(b["est_e"]), float(b["est_n"])
        if math.isfinite(be) and math.isfinite(bn):
            pl.append((be, bn, CONF.log10_nfa_b(float(b["sig_blocks"]), float(b["thr"]))))
    return CONF.confidence(answer_en, pl, 2 * sigma)


# ------------------------------------------------------------------------------------------------------------- E0
def e0(d_valid, d_en, b, sigma, k_sigma=2.0):
    """Combine D's and B's answers (E0, f2_combine.py). D answers iff its X3 fit is valid (d_en = its position, X4's when
    accepted; without a valid fit it is the CFOG position, used only to check B). B answers iff status == ok (b = reply dict
    with est_e / est_n, or None).
      both answer : within k_sigma x sigma -> D's position ("agree"), else refuse
      only D      : D's position
      only B      : B's position, or D's CFOG position when that agrees with B within k_sigma x sigma ("B+D")
    Returns (source, (e, n) or None)."""
    b_ok = b is not None and b.get("status") == "ok" and b.get("est_e") is not None
    be, bn = (float(b["est_e"]), float(b["est_n"])) if b_ok else (float("nan"), float("nan"))
    agree = b_ok and d_en is not None and math.hypot(d_en[0] - be, d_en[1] - bn) <= k_sigma * sigma
    if d_valid and b_ok:
        return ("agree", d_en) if agree else ("refuse", None)
    if d_valid:
        return "D", d_en
    if b_ok:
        return ("B+D", d_en) if agree else ("B", (be, bn))
    return "none", None
