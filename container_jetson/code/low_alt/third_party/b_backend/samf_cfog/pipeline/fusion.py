"""Turning per-tile scores into ranked places, and fusing several models' results (retrieval comparison).

  hits_from_scores   what Index.search does after scoring: sort, thin (a hit within nms_frac x size of a better one is the same
                     place), keep k -> list of dicts (centre_e, centre_n, score, tile_side)
  fuse_scores        score-level fusion on the tile grid: the tiles present in every model's scores, each model's scores either
                     z-scored over those tiles ('avgz') or as they are ('avgraw'), averaged
  rrf (pipeline.locate.rrf) merges ranked place lists (their way: each model's shortlist, then the union by reciprocal rank)
"""
from __future__ import annotations

import numpy as np

from .locate import nms, rrf  # noqa: F401  (rrf re-exported)


def hits_from_scores(xy, s, L, k, nms_frac):
    if not len(s):
        return []
    order = np.argsort(-s)[:max(20 * k, 200)]
    keep = nms(xy[order], nms_frac * L, k)
    return [dict(centre_e=float(xy[order[j], 0]), centre_n=float(xy[order[j], 1]), score=float(s[order[j]]), tile_side=float(L))
            for j in keep]


def _keys(xy, step):
    k = np.round(np.asarray(xy, float) / step).astype(np.int64)
    return k[:, 0] * 10_000_000 + k[:, 1]


def fuse_scores(parts, step, mode="avgz"):
    """parts: [(tile centres, scores)] per model, all on the same tile grid (step metres). -> (centres, fused scores)."""
    ks = [_keys(xy, step) for xy, _ in parts]
    common = ks[0]
    for k in ks[1:]:
        common = np.intersect1d(common, k)
    if not len(common):
        return np.zeros((0, 2)), np.zeros(0)
    xy0, cols = None, []
    for (xy, s), k in zip(parts, ks):
        order = np.argsort(k)
        idx = order[np.searchsorted(k[order], common)]
        v = np.asarray(s, np.float64)[idx]
        if xy0 is None:
            xy0 = np.asarray(xy)[idx]
        if mode == "avgz":
            v = (v - v.mean()) / (v.std() + 1e-9)
        cols.append(v)
    return xy0, np.mean(cols, 0)
