"""AADI pipeline: coarse search -> relative-gap rule -> (clear: coarse winner) / (not clear: reverse CFOG among the top coarse candidates).

    photo + metadata row -> pre-processing (camera, height, flatten north-up) -> CFOG (Sobel 5x5) -> COARSE search of the whole square
    -> relgap = (s1 - s2) / s1 of the two best coarse scores
         relgap >  0.227 : answer = the best coarse peak (its position)
         relgap <= 0.227 : reverse CFOG + ZNCC among the top 4 coarse peaks (ppt/search/reverse_cfog.py): the peak whose cut-out
                           patch matches the photo best is the answer
There is NO fine search, NO crop spread test, NO re-check, NO tilt refinement and NO fine-score rule: the answer is a coarse position
(cell = max(h / fx, (2R + footprint) / 5000)). Every frame is answered (no refusal, no "no match" unless nothing can be computed).
Nothing is trained or fitted.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace

import numpy as np

from ..maps.geo import LocalFrame
from . import reject as _reject
from .area import area_coarse
from .locate import Locator
from .reverse_cfog import reverse_cfog


class AadiLocator(Locator):
    def __init__(self, map_paths, *, gap_thr: float = 0.227, topn: int = 4, frac: int = 4, loc_px: int = 8,
                 select: str = "patch", **kw):
        """gap_thr: the relative-gap threshold (0.227). topn: coarse peaks given to the reverse CFOG. frac: window = n / frac.
        loc_px: local search radius (photo pixels) of the template match. select: "patch" or "wins" (see reverse_cfog)."""
        kw.setdefault("topk", topn)
        super().__init__(map_paths, **kw)
        self.gap_thr, self.topn, self.frac, self.loc_px, self.select = float(gap_thr), int(topn), int(frac), int(loc_px), select

    def locate_area(self, img, m) -> dict:
        t = time.perf_counter()
        fr = LocalFrame(float(m["lat_sc"]), float(m["lon_sc"]), self.map.crs)   # origin = search centre
        hfn = self.height_fn(m, fr)
        F_raw = self.frame_from_meta(img, m, ground=None)[0]

        def frame_fn(ne_map):
            if ne_map is None or hfn is None:
                return F_raw
            return replace(F_raw, h=float(hfn(np.asarray(ne_map, float).reshape(1, 2))[0]))

        sampler = lambda w: self.map.sample_window(fr, w)  # noqa: E731
        cands, info = area_coarse(frame_fn, sampler, self.off.copy(), self.area_radius_m, height_fn=hfn, **self.coarse_kw)
        info.pop("_F0", None)
        out = dict(status="no_match", lat=np.nan, lon=np.nan, path="", relgap=np.nan, rr_winner=0, rr_patch=np.nan, rr_wins=-1,
                   coarse_gsd=info.get("coarse_gsd", np.nan), n_coarse=len(cands), t_coarse=info.get("t_total", np.nan))
        if not cands:
            out["ms"] = (time.perf_counter() - t) * 1000
            return out
        out["relgap"] = _reject.coarse_stat([c["score"] for c in cands], "relgap")
        pick, patch = 0, [float("nan")] * len(cands)
        if out["relgap"] <= self.gap_thr:                 # winner not clear: reverse CFOG among the top coarse peaks
            t1 = time.perf_counter()
            r = reverse_cfog(cands, frame_fn, sampler, topn=self.topn, frac=self.frac, loc_px=self.loc_px, select=self.select)
            out["t_reverse"] = time.perf_counter() - t1
            if r["winner"] is not None:
                pick = r["winner"]
                for i, v in zip(r["used"], r["patch"]):
                    patch[i] = v
                k = r["used"].index(pick)
                out.update(path="reverse_cfog", rr_patch=r["patch"][k], rr_wins=r["wins"][k])
            else:
                out["path"] = "coarse_top1_fallback"      # nothing could be cut out: keep the coarse winner
        else:
            out["path"] = "coarse_top1"
        out["rr_winner"] = int(pick) + 1                  # coarse rank (1-based) of the answered peak
        ne = cands[pick]["ne"]
        la, lo = fr.ne_to_latlon(np.array([[ne[0] - self.off[0], ne[1] - self.off[1]]]))
        out.update(status="ok", lat=float(la[0]), lon=float(lo[0]))
        # every coarse peak: [lat, lon, coarse score, mean patch score (NaN if not evaluated)]
        cl = []
        for i, c in enumerate(cands):
            cla, clo = fr.ne_to_latlon(np.array([[c["ne"][0] - self.off[0], c["ne"][1] - self.off[1]]]))
            cl.append([round(float(cla[0]), 7), round(float(clo[0]), 7), round(float(c["score"]), 4),
                       None if not np.isfinite(patch[i]) else round(float(patch[i]), 4)])
        out["cands"] = json.dumps(cl)
        out["ms"] = (time.perf_counter() - t) * 1000
        return out
