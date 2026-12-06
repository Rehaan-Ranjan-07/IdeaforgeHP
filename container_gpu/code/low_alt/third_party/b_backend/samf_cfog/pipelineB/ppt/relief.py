"""Relief (terrain) displacement of a NOT-orthorectified map: measured against Sentinel-2, then removed once.

Why: the PS final map is "Airbus optical imagery ... not orthorectified". A map that is only map-projected (Airbus
'Projected' level: north-up UTM computed on ONE height for the whole scene) shows every ground point at its true
position + (h - h_ref) * tan(view angle), pointing away from the satellite. Flat ground stays put, hills slide sideways
by tens of metres (200 m relief at 20 deg -> 73 m) - far more than the PS tolerance (~8-15 m).

Fix without the satellite's sensor model (the dev Airbus file has no RPC / DIMAP): Sentinel-2 is orthorectified
(terrain-corrected) and its own error is a near-constant few metres. So the map-vs-Sentinel-2 shift, measured tile
by tile (CFOG + FFT, like the pipeline) and regressed on each tile's ground height (public DEM), gives
    shift(P) = c + k * (h(P) - h_ref)       k = tan(view angle) x (direction away from the satellite)
and k is NOT biased by Sentinel-2's constant error. The map is then resampled once:
    corrected(P) = map(P + k * (h(P) - h_ref))   (+ c only when it is large, see fit_relief)
Separate scenes (files) are separate acquisitions with their own view angle -> fit and correct each file on its own.
Uses only the map, public Sentinel-2 + DEM -> the same for any region (prepare window, no test images involved).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .dense import cfog, match_translation
from .geo import LocalFrame, OrthoRaster, visible_bands
from .rectify import Window


def map_frame(ds) -> LocalFrame:
    """Local north/east metre frame at the centre of a raster."""
    from pyproj import Transformer
    b = ds.bounds
    lon0, lat0 = Transformer.from_crs(ds.crs, "EPSG:4326", always_xy=True).transform((b.left + b.right) / 2,
                                                                                       (b.bottom + b.top) / 2)
    return LocalFrame(lat0, lon0, ds.crs)


def heights_ne(dem, fr: LocalFrame, ne) -> np.ndarray:
    lat, lon = fr.ne_to_latlon(np.asarray(ne, float).reshape(-1, 2))
    return dem.height(lat, lon)


def tile_shifts(mapr, s2_files, fr: LocalFrame, tile_m: float = 800.0, stride_m: float = 400.0, search_m: float = 80.0,
                gsd: float = 10.0, sigma: float = 1.5, min_cover: float = 0.8, bounds=None,
                verbose: bool = False) -> pd.DataFrame:
    """Where the Sentinel-2 content sits in the map (metres north / east), for overlapping tiles and every date.
    Template = Sentinel-2 tile, reference = map tile + search margin around the same centre. bounds = (left, bottom,
    right, top) in the map CRS limits the tiles to part of the map (default: the whole file)."""
    b = mapr.ds.bounds
    if bounds is not None:
        b = type("B", (), dict(left=bounds[0], bottom=bounds[1], right=bounds[2], top=bounds[3]))
    xy = np.array([[b.left, b.bottom], [b.right, b.top]])
    lo, hi = fr.xy_to_ne(xy)            # approx. extent in the local frame (grid vs true north < 2 deg)
    m = tile_m / 2 + search_m
    ns = np.arange(min(lo[0], hi[0]) + m, max(lo[0], hi[0]) - m + 1, stride_m)
    es = np.arange(min(lo[1], hi[1]) + m, max(lo[1], hi[1]) - m + 1, stride_m)
    tw, sp = int(round(tile_m / gsd)), int(round(search_m / gsd))
    W = tw + 2 * sp
    s2s = [(Path(f).name[:24], OrthoRaster(f, bands=[1, 2, 3])) for f in s2_files]
    rows = []
    for n in ns:
        for e in es:
            r, rm = mapr.sample_window(fr, Window(gsd, W, W, (W - 1) / 2 - e / gsd, (W - 1) / 2 + n / gsd))
            if rm.mean() < min_cover:            # map tile read once, matched against every Sentinel-2 date
                continue
            for name, s2 in s2s:
                q, qm = s2.sample_window(fr, Window(gsd, tw, tw, (tw - 1) / 2 - e / gsd, (tw - 1) / 2 + n / gsd))
                if qm.mean() < min_cover:
                    continue
                res = match_translation(q, qm, r, rm, sigma_space=sigma, feat=cfog)
                if res is None:
                    continue
                rows.append(dict(s2=name, n=float(n), e=float(e), shift_n=-(res["dy"] - sp) * gsd,
                                 shift_e=(res["dx"] - sp) * gsd, score=float(res["score"]), ratio=float(res["ratio"]),
                                 edge=bool(max(abs(res["dx"] - sp), abs(res["dy"] - sp)) >= sp - 1)))
    if verbose:
        print(f"  {len(rows)} tile-date matches ({len(ns) * len(es)} tiles x {len(s2s)} dates)", flush=True)
    return pd.DataFrame(rows)


def add_tile_heights(t: pd.DataFrame, dem, fr: LocalFrame, tile_m: float, k: int = 9) -> pd.DataFrame:
    """Median ground height and spread (p90 - p10) inside every tile."""
    g = np.linspace(-tile_m / 2, tile_m / 2, k)
    off = np.array([(a, c) for a in g for c in g])
    med, spr = [], []
    for n, e in zip(t.n, t.e):
        h = heights_ne(dem, fr, off + [n, e])
        h = h[np.isfinite(h)]
        med.append(float(np.median(h)) if h.size else np.nan)
        spr.append(float(np.percentile(h, 90) - np.percentile(h, 10)) if h.size else np.nan)
    return t.assign(h=med, h_spread=spr)


def fit_relief(t: pd.DataFrame, map_heights=None, min_ratio: float = 1.15, h_ref=None) -> dict:
    """Robust fit shift = c + k (h - h_ref), north and east separately (same design). Returns c, k, standard error
    of k, view angle / direction implied, the displacement the slope predicts across the map's own height range, and
    whether a correction is warranted (slope clearly measured AND it moves something by >= 5 m)."""
    g = t[(t.ratio >= min_ratio) & ~t.edge & t.h.notna()].copy()
    hm = np.asarray(map_heights if map_heights is not None else g.h, float)
    hm = hm[np.isfinite(hm)]
    h_ref = float(np.median(hm)) if h_ref is None else float(h_ref)
    out = dict(n_tiles=int(len(g)), n_all=int(len(t)), h_ref=h_ref, tile_h_range=np.nan, c=(np.nan, np.nan),
               k=(np.nan, np.nan), k_se=np.nan, resid_m=np.nan, apply=False, apply_c=False, note="")
    if len(g) < 8:
        out["note"] = f"only {len(g)} tiles with a clear Sentinel-2 match - cannot measure"
        return out
    keep = np.ones(len(g), bool)
    X = np.c_[np.ones(len(g)), g.h.values - h_ref]
    Y = g[["shift_n", "shift_e"]].values
    for _ in range(4):   # least squares, drop outliers (3 x robust spread, at least 5 m), repeat
        B, *_ = np.linalg.lstsq(X[keep], Y[keep], rcond=None)
        r = np.hypot(*(Y - X @ B).T)
        s = 1.4826 * np.median(r[keep])
        new = r <= max(3 * s, 5.0)
        if (new == keep).all():
            break
        keep = new
    Xk, rk = X[keep], (Y - X @ B)[keep]
    dof = max(1, keep.sum() - 2)
    s2 = (rk ** 2).sum(0) / dof                               # residual variance north / east
    cov = np.linalg.inv(Xk.T @ Xk)
    k_se = float(np.sqrt(cov[1, 1] * s2.mean()))
    c, k = B[0], B[1]
    hr = float(np.percentile(g.h[keep], 95) - np.percentile(g.h[keep], 5))
    span = float(np.hypot(*k) * (np.percentile(hm, 98) - np.percentile(hm, 2))) if hm.size else 0.0
    out.update(n_used=int(keep.sum()), tile_h_range=hr, c=(float(c[0]), float(c[1])), k=(float(k[0]), float(k[1])),
               k_se=k_se, resid_m=float(np.sqrt(s2.mean())), view_deg=float(np.degrees(np.arctan(np.hypot(*k)))),
               away_az_deg=float(np.degrees(np.arctan2(k[1], k[0])) % 360), span_m=span)
    t_stat = np.hypot(*k) / max(k_se, 1e-9)
    if hr < 30:
        out["note"] = (f"tiles cover only {hr:.0f} m of height - slope not measurable"
                       + (f"; the map spans {np.percentile(hm, 98) - np.percentile(hm, 2):.0f} m: hills UNCHECKED"
                          if hm.size and np.percentile(hm, 98) - np.percentile(hm, 2) > 60 else ""))
    elif t_stat >= 4 and span >= 5.0:   # < 5 m: within Sentinel-2's own error (ortho control: 2.9 m)
        out["apply"] = True
        out["note"] = (f"relief displacement found: {np.hypot(*k):.3f} m per m of height (view angle ~{out['view_deg']:.1f}"
                       f" deg, hills move towards azimuth {out['away_az_deg']:.0f} deg), up to {span:.0f} m across the map")
    else:
        out["note"] = f"no relief displacement (slope {np.hypot(*k):.3f} +- {k_se:.3f}, moves <= {span:.1f} m)"
    out["apply_c"] = bool(np.hypot(*c) > 10.0)   # Sentinel-2 itself is a few metres off: only remove LARGE offsets
    return out


def correction_shift(dem, fr: LocalFrame, k, h_ref: float, c=(0.0, 0.0)):
    """shift_fn for resample_shifted: corrected(P) = map(P + c + k (h(P) - h_ref))."""
    k, c = np.asarray(k, float), np.asarray(c, float)

    def fn(ne):
        h = heights_ne(dem, fr, ne)
        h = np.where(np.isfinite(h), h, h_ref)
        return c[None] + (h - h_ref)[:, None] * k[None]
    return fn


def fit_and_correct(map_path, out_path, dem, s2_files, fr: LocalFrame, h_ref: float, map_heights, search_m: float,
                    bounds=None, tile_m: float = 800.0, stride_m: float = 400.0, max_passes: int = 3,
                    force: bool = False, tiles_csv=None, first_tiles=None, log=print) -> dict:
    """Measure the hill shift, write the corrected map, then measure what is LEFT on the corrected map and add it, until
    no clear slope remains (at most max_passes measurements). Why: a tile gets ONE shift, but on a hillside tile at a
    steep view the content inside it moves by very different amounts (valley vs ridge) and the match follows the valley
    part -> one pass under-estimates steep views (SIMULATED 30 deg -> 24.7 deg; 10 / 20 deg fine). On the corrected map
    the leftover shift is small, so the next pass measures it accurately. The corrected map is always written from the
    ORIGINAL file with the summed slope (one resampling). Returns the first-pass fit with k / view angle replaced by the
    total, plus 'passes' (per-pass k and note) and 'corrected' (out_path or ""). first_tiles = pass-1 tiles if known."""
    from .geo import OrthoRaster
    fits, k_tot, cur = [], np.zeros(2), None
    for i in range(max_passes):
        if i == 0 and first_tiles is not None:     # already measured (with heights), e.g. cached by a test
            t = first_tiles
        else:
            mapr = OrthoRaster(out_path if i else map_path)
            t = tile_shifts(mapr, s2_files, fr, tile_m, stride_m, search_m, bounds=bounds)
            mapr.ds.close()
            t = add_tile_heights(t, dem, fr, tile_m) if len(t) else t
        if tiles_csv is not None and len(t):
            t.to_csv(f"{tiles_csv}.pass{i}.csv" if i else tiles_csv, index=False)
        f = fit_relief(t, map_heights=map_heights, h_ref=h_ref) if len(t) else dict(apply=False, k=(np.nan, np.nan),
                                                                                   note="no Sentinel-2 overlap")
        fits.append(f)
        k = np.asarray(f.get("k", (np.nan, np.nan)), float)
        log(f"  relief pass {i + 1}: {f['note']}")
        do = bool(f.get("apply")) or (i == 0 and force and np.isfinite(k).all())
        if not do:
            break
        if i and np.hypot(*k) >= np.hypot(*np.asarray(fits[-2]["k"], float)):
            log("  leftover slope did not shrink -> stop (keeping the previous correction)")
            break
        k_tot = k_tot + k
        log(f"  writing corrected map, total slope ({k_tot[0]:+.4f}, {k_tot[1]:+.4f}) -> {Path(out_path).name}")
        resample_shifted(map_path, out_path, fr, correction_shift(dem, fr, k_tot, h_ref), verbose=False)
        cur = str(out_path)
    out = dict(fits[0])
    if cur:
        out.update(k=(float(k_tot[0]), float(k_tot[1])), view_deg=float(np.degrees(np.arctan(np.hypot(*k_tot)))),
                   away_az_deg=float(np.degrees(np.arctan2(k_tot[1], k_tot[0])) % 360))
    out["passes"] = [dict(k=tuple(float(v) for v in f.get("k", (np.nan, np.nan))), note=f["note"]) for f in fits]
    out["corrected"] = cur or ""
    return out


def projected_shift(dem, fr: LocalFrame, k, h_ref: float, iters: int = 4):
    """TEST ONLY: shift_fn that turns an orthorectified map into a synthetic 'Projected' one: content of ground point
    P appears at Q = P + k (h(P) - h_ref), so out(Q) = ortho(P), P solved by fixed-point iteration."""
    k = np.asarray(k, float)

    def fn(q):
        p = q.copy()
        for _ in range(iters):
            h = heights_ne(dem, fr, p)
            h = np.where(np.isfinite(h), h, h_ref)
            p = q - (h - h_ref)[:, None] * k[None]
        return p - q
    return fn


def _interp_matrix(n_full: int, pos_coarse: np.ndarray) -> np.ndarray:
    """(n_full x n_coarse) linear-interpolation weights from coarse sample positions (pixel offsets) to 0..n_full-1."""
    x = np.arange(n_full, dtype=float)
    i = np.clip(np.searchsorted(pos_coarse, x, side="right") - 1, 0, len(pos_coarse) - 2)
    f = (x - pos_coarse[i]) / (pos_coarse[i + 1] - pos_coarse[i])
    M = np.zeros((n_full, len(pos_coarse)))
    M[np.arange(n_full), i] = 1 - f
    M[np.arange(n_full), i + 1] = f
    return M


def _read_clipped(src, bands, c0, r0, c1, r1) -> np.ndarray:
    """Read raster columns c0..c1, rows r0..r1 (may stick out; outside = 0) without rasterio's slow boundless read."""
    from rasterio.windows import Window as RWindow
    data = np.zeros((len(bands), r1 - r0, c1 - c0), src.dtypes[0])
    a0, a1 = max(c0, 0), min(c1, src.width)
    b0, b1 = max(r0, 0), min(r1, src.height)
    if a1 > a0 and b1 > b0:
        data[:, b0 - r0:b1 - r0, a0 - c0:a1 - c0] = src.read(bands, window=RWindow(a0, b0, a1 - a0, b1 - b0))
    return data


def resample_shifted(src_path, out_path, fr: LocalFrame, shift_fn, bounds=None, bands=None, block: int = 2048,
                     step: int = 16, verbose: bool = True) -> Path:
    """Write out(P) = src(P + shift_fn(P)) as ONE gray band (visible bands -> gray, like the map readers) on the
    source grid, optionally cut to bounds = (left, bottom, right, top) in the map CRS. The shift (metres north / east)
    is evaluated every `step` pixels and interpolated (DEM detail is 30 m). 0 = no data. Block-wise: low memory."""
    import cv2
    import rasterio
    from rasterio.windows import Window as RWindow
    from rasterio.windows import from_bounds

    src = rasterio.open(src_path)
    bands = bands or (visible_bands(src, verbose=False) if src.count >= 4 else list(range(1, min(src.count, 3) + 1)))
    if bounds is not None:
        w = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        col0, row0, W, H = int(w.col_off), int(w.row_off), int(w.width), int(w.height)
    else:
        col0, row0, W, H = 0, 0, src.width, src.height
    tr_out = src.transform * src.transform.translation(col0, row0)
    prof = dict(driver="GTiff", width=W, height=H, count=1, dtype=src.dtypes[0], crs=src.crs, transform=tr_out,
                nodata=0, tiled=True, blockxsize=512, blockysize=512, compress="deflate", predictor=2, BIGTIFF="IF_SAFER")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    inv = ~src.transform
    nb = ((H + block - 1) // block) * ((W + block - 1) // block)
    done = 0
    with rasterio.open(out_path, "w", **prof) as dst:
        for r0 in range(0, H, block):
            for c0 in range(0, W, block):
                h, w = min(block, H - r0), min(block, W - c0)
                pc = np.unique(np.r_[np.arange(0, w, step), w - 1]).astype(float)
                pr = np.unique(np.r_[np.arange(0, h, step), h - 1]).astype(float)
                CC, RR = np.meshgrid(c0 + pc + 0.5, r0 + pr + 0.5)
                x, y = tr_out * (CC.ravel(), RR.ravel())
                ne = fr.xy_to_ne(np.c_[x, y])
                qxy = fr.ne_to_xy(ne + shift_fn(ne))
                sc, sr = inv * (qxy[:, 0], qxy[:, 1])
                sc, sr = np.asarray(sc).reshape(CC.shape) - 0.5, np.asarray(sr).reshape(CC.shape) - 0.5
                if len(pc) > 1 and len(pr) > 1:
                    Mx, My = _interp_matrix(w, pc), _interp_matrix(h, pr)
                    mapc, mapr_ = My @ sc @ Mx.T, My @ sr @ Mx.T
                else:
                    mapc, mapr_ = np.broadcast_to(sc, (h, w)), np.broadcast_to(sr, (h, w))
                a0, a1 = int(np.floor(mapc.min())) - 2, int(np.ceil(mapc.max())) + 3
                b0, b1 = int(np.floor(mapr_.min())) - 2, int(np.ceil(mapr_.max())) + 3
                data = _read_clipped(src, bands, a0, b0, a1, b1)
                img = data[0] if len(bands) == 1 else cv2.cvtColor(np.ascontiguousarray(np.moveaxis(data[:3], 0, -1)),
                                                                   cv2.COLOR_RGB2GRAY)
                mx, my = (mapc - a0).astype(np.float32), (mapr_ - b0).astype(np.float32)
                out = cv2.remap(np.ascontiguousarray(img), mx, my, cv2.INTER_LINEAR, borderValue=0)
                ok = cv2.remap((img > 0).astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderValue=0).astype(bool)
                out[~ok] = 0
                dst.write(out, 1, window=RWindow(c0, r0, w, h))
                done += 1
                if verbose and (done % 20 == 0 or done == nb):
                    print(f"  {out_path.name}: block {done}/{nb}", flush=True)
    return out_path
