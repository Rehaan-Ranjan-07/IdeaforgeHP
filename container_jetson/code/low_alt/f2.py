"""low_alt 2.0.0 = F'' on D's side: settings, reach NMS, X4 pose with the BIC accept.

Port of final_low_jet/code (kit/ours/code/eval/x4_pose.py + final/x4_bic.py, x3_rerank.py's early stop, q04_vote_cfog.py's
GEOLOC_NMS_REACH). The numbers are the source's, unchanged. Settings come from f2.json; GEOLOC_LOW_MODE=legacy|f2 overrides
its mode, and legacy turns every F'' part off (the 1.x pipeline, constants.json and rule/ as they were).

scipy is imported inside functions (see low_alt/__init__.py).
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def settings():
    """f2.json with the mode override applied. Legacy: every part off."""
    s = json.load(open(os.path.join(HERE, "f2.json")))
    mode = os.environ.get("GEOLOC_LOW_MODE", s["mode"]).strip().lower()
    if mode not in ("f2", "legacy"):
        raise ValueError(f"GEOLOC_LOW_MODE={mode!r}: expected f2 or legacy")
    s["mode"] = mode
    if mode == "legacy":
        s.update(nms_reach={"on": False, "max_alt_m": 0.0}, x3_early_stop_inliers=0, answer="frozen_rule",
                 x4={"on": False}, samf="paper", prep=None, b={"on": False})
    elif "GEOLOC_LOW_B" in os.environ:
        s["b"] = dict(s["b"], on=os.environ["GEOLOC_LOW_B"] == "1")
    if "GEOLOC_B_START" in os.environ and s.get("b"):
        if os.environ["GEOLOC_B_START"] not in ("lazy", "eager"):
            raise ValueError(f"GEOLOC_B_START={os.environ['GEOLOC_B_START']!r}: expected lazy or eager")
        s["b"] = dict(s["b"], start=os.environ["GEOLOC_B_START"])
    if "GEOLOC_B_OVERLAP" in os.environ and s.get("b"):
        s["b"] = dict(s["b"], overlap=os.environ["GEOLOC_B_OVERLAP"] == "1")
    return s


def nms_reach(xy, radius, k):
    """Greedy NMS in score order (xy sorted best first), Chebyshev box: a tile is suppressed only if its centre lies inside an
    already kept tile's CFOG reach (|dE|, |dN| <= radius = cfog_margin x tile side). q04_vote_cfog.search, GEOLOC_NMS_REACH=1."""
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
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(w) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def to_world(px, py, ce, cn, g, w, h):
    """Pixel of a north-up w x h crop at g m/px centred on (ce, cn) -> map (E, N) (x3_rerank.to_world)."""
    return ce + (px - (w - 1) / 2) * g, cn + ((h - 1) / 2 - py) * g


def x4_solve(G_rep, M, h0, pos0, g, prior_deg, prior_h_frac, f_scale_px, min_points):
    """x4_pose.solve. G_rep (n, 2): ground E, N of each matched query pixel relative to the camera's nadir under the reported
    attitude; M (n, 2): its matched map E, N; pos0: start position (E, N); g: m/px. Attitude error (3 angles) + position + height
    fitted with the reported attitude as a soft prior. Returns a dict or None (fewer than min_points)."""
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
    """x4_bic.py: keep the free-attitude fit iff it lowers BIC, n2 ln(rms_fixed^2 / rms_free^2) > 3 ln(n2) (3 extra angles,
    n2 = 2 x points), and the solver converged. Returns (e, n, info): the X4 position when accepted, else X3's."""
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


# ------------------------------------------------------------------------------------------------------------- E0
def e0(d_valid, d_en, b, sigma, k_sigma=2.0):
    """f2_combine.py: D answers iff its X3 fit is valid (d_en = its position, X4's when accepted; without a valid fit it is the CFOG
    position, used only to check B). B answers iff status == ok (b = reply dict with est_e / est_n, or None).
      both answer : within k_sigma x sigma -> D's position ("agree"), else refuse
      only D      : D's position
      only B      : B's position, or D's CFOG position when that agrees with B within k_sigma x sigma ("B+D", as F was scored)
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
