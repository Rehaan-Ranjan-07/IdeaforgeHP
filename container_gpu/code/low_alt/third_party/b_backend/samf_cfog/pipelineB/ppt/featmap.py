"""Precomputed coarse map features ("feature map") for the whole-area (5 km) search.

The coarse search compares edge directions (CFOG, 9 channels) of the photo and the map on a ~2 m grid. The best
fingerprint ("pooled": CFOG at 1 m, averaged into 2 m cells, ppt/area.py) costs ~10 s per frame on a CPU-only host if the
map part is computed live (reading the map at full detail + CFOG on 100 Mpx) - far too slow for the Jetson. But the
map does not change between photos (the PS gives it 24-48 h before the test), so its features are computed ONCE here
and stored as a 9-band uint8 GeoTIFF in the map's own grid. Per photo, the search window is then cut out with the
same fast affine reader as the map itself (ppt/geo.py), no CFOG on the map at all.

    build_feature_map(map_paths, "map.feat2.tif")      # once per map (scripts/prepare_map.py --features)
    fm = FeatureMap("map.feat2.tif")                    # per photo: fm.sample(frame, window) -> (R, valid)

Grid north vs true north differ by the meridian convergence (< 1 deg in a UTM zone): the orientation channels are
20 deg apart and the coarse search tries +-3 deg turns, so this is ignored.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .rectify import Window


class GridFrame:
    """Stand-in for LocalFrame whose N / E axes are the map grid's y / x (reads the map in its own grid)."""

    def __init__(self, x0: float, y0: float):
        self.xy0 = np.array([x0, y0], float)

    def ne_to_xy(self, ne) -> np.ndarray:
        ne = np.asarray(ne, float).reshape(-1, 2)
        return self.xy0 + ne[:, ::-1]


def build_feature_map(map_paths, out_path, cell_m: float = 2.0, K: int = 2, sigma: float = 3.0, chunk: int = 3072,
                      pad_cells: int = 24, tile: int = 4096, verbose: bool = True) -> Path:
    """Pooled CFOG features of the whole map on a cell_m grid (map CRS) -> 9-band uint8 GeoTIFF (x255).
    Valid cells always have channel 1 >= 1 (a flat valid cell is not mistaken for "no map")."""
    import rasterio
    import torch
    from rasterio.transform import from_origin
    from rasterio.windows import Window as RWindow
    from .area import pooled_map_features
    from .locate import open_map
    mapr = open_map(map_paths)
    parts = getattr(mapr, "parts", [mapr])
    left = min(p.ds.bounds.left for p in parts)
    right = max(p.ds.bounds.right for p in parts)
    bottom = min(p.ds.bounds.bottom for p in parts)
    top = max(p.ds.bounds.top for p in parts)
    W, H = int(np.ceil((right - left) / cell_m)), int(np.ceil((top - bottom) / cell_m))
    out_path = Path(out_path)
    prof = dict(driver="GTiff", width=W, height=H, count=9, dtype="uint8", crs=mapr.crs,
                transform=from_origin(left, top, cell_m, cell_m), tiled=True, blockxsize=512, blockysize=512,
                compress="none", interleave="pixel", BIGTIFF="IF_SAFER")
    gf = GridFrame(left, top)
    t0 = time.perf_counter()
    with rasterio.open(out_path, "w", **prof) as dst:
        dst.update_tags(ppt_featmap=json.dumps(dict(kind="pooled_cfog", cell_m=cell_m, K=K, sigma=sigma, scale=255)))
        n_chunks = int(np.ceil(H / chunk)) * int(np.ceil(W / chunk))
        k = 0
        for cy in range(0, H, chunk):
            for cx in range(0, W, chunk):
                k += 1
                h, w = min(chunk, H - cy), min(chunk, W - cx)
                ya, xa = max(0, cy - pad_cells), max(0, cx - pad_cells)
                yb, xb = min(H, cy + h + pad_cells), min(W, cx + w + pad_cells)
                # window pixel (c, r) = global cell (c + xa, r + ya), centre x = left + (c + xa + 0.5) * cell
                win = Window(cell_m, xb - xa, yb - ya, -0.5 - xa, -0.5 - ya)
                R, v = pooled_map_features(lambda ww: mapr.sample_window(gf, ww), win, K, sigma, tile=tile)
                q = (R.clamp(0, 1) * 255 + 0.5).to(torch.uint8).cpu().numpy()
                del R
                torch.cuda.empty_cache()
                q[~v] = 0
                q[..., 0] = np.where(v, np.maximum(q[..., 0], 1), 0)
                core = q[cy - ya:cy - ya + h, cx - xa:cx - xa + w]
                dst.write(np.moveaxis(core, -1, 0), window=RWindow(cx, cy, w, h))
                if verbose:
                    print(f"  chunk {k}/{n_chunks}: valid {v.mean():.0%}, {time.perf_counter() - t0:.0f} s", flush=True)
    if verbose:
        print(f"  {out_path.name}: {W}x{H} cells of {cell_m} m, {out_path.stat().st_size / 1e9:.2f} GB, "
              f"{time.perf_counter() - t0:.0f} s", flush=True)
    return out_path


class FeatureMap:
    """Reader for a feature map written by build_feature_map."""

    def __init__(self, path):
        from .geo import OrthoRaster
        self.path = Path(path)
        self.r = OrthoRaster(self.path, bands=list(range(1, 10)))
        meta = json.loads(self.r.ds.tags().get("ppt_featmap", "{}"))
        if meta.get("kind") != "pooled_cfog":
            raise ValueError(f"{path} is not a feature map (scripts/prepare_map.py --features)")
        self.cell, self.K, self.sigma = float(meta["cell_m"]), int(meta["K"]), float(meta["sigma"])

    def sample(self, frame, window: Window):
        """Coarse features for a local window -> (torch (H, W, 9) float32 on the GPU, unit length per cell; valid)."""
        import torch
        img, v = self.r.sample_window(frame, window, gray=False)
        R = torch.from_numpy(np.ascontiguousarray(img)).to("cuda").float()
        R = R / (R.norm(dim=-1, keepdim=True) + 1e-6)
        R *= torch.from_numpy(v).to("cuda")[..., None].float()
        return R, v

    def sampler(self, frame):
        """-> callable(window) for area_localize(feat_sampler=...), carrying cell / K / sigma."""
        return _FeatSampler(self, frame)


class _FeatSampler:
    def __init__(self, fm: FeatureMap, frame):
        self.fm, self.frame = fm, frame
        self.cell, self.K, self.sigma = fm.cell, fm.K, fm.sigma

    def __call__(self, window: Window):
        return self.fm.sample(self.frame, window)


def default_path(map_paths) -> Path:
    """ppt_derived/<first map file stem>.feat2.tif in the map's folder. Derived files live in their own subfolder so
    that no pattern matching the map files (e.g. PNEO3_*.tif) can ever pick them up by mistake."""
    p = Path(map_paths[0] if isinstance(map_paths, (list, tuple)) else map_paths)
    d = p.parent / "ppt_derived"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{p.stem}.feat2.tif"
